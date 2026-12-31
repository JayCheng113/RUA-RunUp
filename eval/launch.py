"""Run the TurboRUA LIBERO protocol on a single host."""

import argparse
import asyncio
import hashlib
import json
import os
import selectors
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from . import runtime
from .cases import select, starts
from .protocol import CONFIG, ROOT, key, read, sha
from .runtime import RUN, begin, exclusive, finish, official, save
from .verify_model import WEIGHTS, check_export_layout, manifest


def requested_step():
    value = os.environ.get("EVAL_STEP")
    if value is None:
        return None
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError("EVAL_STEP must be a positive integer")
    return int(value)


def checkpoint_step(model, hashes, metadata):
    """Resolve a checkpoint from its contents, never from its directory name."""
    sources = {}
    stages = set()
    for filename, field in (
        ("trainer_state.json", "global_step"),
        ("ready.json", "step"),
        ("course_state.json", "step"),
    ):
        path = model / filename
        if path.exists():
            state = read(path)
            step = state.get(field) if isinstance(state, dict) else None
            if type(step) is not int or step < 1:
                raise ValueError(f"Invalid {field} in {path}")
            sources[filename] = step
            if filename in ("ready.json", "course_state.json"):
                stages.add(state.get("stage"))
            if filename == "ready.json":
                actual = {**hashes, **metadata}
                actual.pop("ready.json", None)
                if state.get("model_sha256") != actual:
                    raise ValueError("Model files differ from the checkpoint receipt")
    if "course_state.json" in sources and "ready.json" not in sources:
        raise ValueError("Uncommitted checkpoint, missing ready.json")
    if len(stages) > 1 or not stages.issubset({"language", "visual", "visual_sft"}):
        raise ValueError("Inconsistent checkpoint stages")
    release = read(ROOT / "dataset/model_manifest.json")
    # A damaged public download must not fall back to a user-labelled custom model.
    if (model / "SHA256SUMS").is_file() and WEIGHTS in hashes:
        declared = manifest(model)
        for name, digest in {**metadata, **hashes}.items():
            if name in declared and digest != declared[name]:
                raise ValueError(f"Checkpoint differs from SHA256SUMS for {name}")
    if hashes == {WEIGHTS: release[WEIGHTS]}:
        for name, digest in release.items():
            if name != WEIGHTS and metadata.get(name) != digest:
                raise ValueError(f"Published policy has mismatched inference file {name}")
        sources["published_sha256"] = 2560
    explicit = requested_step()
    if explicit is not None:
        sources["EVAL_STEP"] = explicit
    if not sources:
        raise ValueError("Cannot infer checkpoint step. Supply EVAL_STEP for a custom export.")
    if len(set(sources.values())) != 1:
        raise ValueError(f"Conflicting checkpoint steps: {sources}")
    return next(iter(sources.values())), next(iter(sources))


def inspect_model(model):
    model = Path(model).expanduser().resolve(strict=True)
    if read(model / "config.json")["model_type"] != CONFIG["model_type"]:
        raise ValueError("Expected Qwen3.5-4B")
    if (
        sha(model / "chat_template.jinja")
        != CONFIG["upstream_sha256"]["turborua/models/qwen3_5/chat_template.jinja"]
    ):
        raise ValueError("Expected the pinned TurboRUA Qwen3.5 chat template")
    processor = next(
        (
            model / name
            for name in ("processor_config.json", "preprocessor_config.json")
            if (model / name).is_file()
        ),
        None,
    )
    if processor is None:
        raise FileNotFoundError("Supply a complete model with tokenizer and image processor")
    for path in (model / "tokenizer.json", model / "tokenizer_config.json", processor):
        value = read(path)
        if not isinstance(value, dict) or not value:
            raise ValueError(f"Empty or invalid configuration in {path}")
    parts = sorted(model.glob("*.safetensors"))
    if not parts or list(model.glob("*adapter*")):
        raise ValueError("A full safetensors checkpoint is required")
    check_export_layout(model, parts)
    hashes = {part.name: sha(part) for part in parts}
    digest = (
        next(iter(hashes.values()))
        if len(hashes) == 1
        else hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    )
    metadata = {
        f.name: sha(f)
        for f in model.glob("*")
        if f.is_file() and f.suffix in {".json", ".jinja", ".txt"}
    }
    step, source = checkpoint_step(model, hashes, metadata)
    return dict(
        path=str(model), sha=digest, parts=hashes, metadata=metadata, step=step, step_source=source
    )


def verify_upstream(repo):
    """Check files used for prompting, action execution, termination and scoring."""
    for name, digest in CONFIG["upstream_sha256"].items():
        if sha(repo / name) != digest:
            raise ValueError(f"Expected the pinned version of {name}")


def audit():
    from omegaconf import OmegaConf

    verify_upstream(Path(os.environ["TURBORUA_ROOT"]))
    source = ROOT / "eval/configs/rollout.yaml"
    cfg = OmegaConf.load(source)
    roll = cfg.actor_rollout_ref.rollout
    assert (roll.max_model_len, roll.n_gpus_per_node, roll.n) == (
        CONFIG["max_context"],
        8,
        1,
    )
    assert (roll.temperature, roll.tensor_model_parallel_size) == (
        CONFIG["temperature"],
        1,
    )
    assert (
        cfg.data.seed == CONFIG["seed"] and cfg.data.apply_chat_template_kwargs.enable_thinking is False
    )
    assert int(os.environ["TURBORUA_SEED"]) == CONFIG["seed"]
    assert int(os.environ["TURBORUA_TURN_TOKENS"]) == CONFIG["max_turn_tokens"]
    assert int(os.environ["TURBORUA_REPEAT_STOP"]) == CONFIG["repeat_stop"]
    versions = {name: version(name) for name in CONFIG["versions"]}
    if versions != CONFIG["versions"]:
        raise ValueError(f"Package versions differ from eval/configs/libero.json: {versions}")
    code = {p.name: sha(p) for p in Path(__file__).parent.glob("*.py") if p.name != "analyze.py"}
    code["launcher"] = sha(ROOT / "eval/eval_libero.sh")
    model = inspect_model(os.environ["MODEL"])
    return dict(
        source=str(source),
        source_sha=sha(source),
        versions=versions,
        models={str(model["step"]): model},
        episodes=sha(runtime.EPISODES),
        settings=CONFIG,
        code=code,
    )


async def preflight(model, step):
    """Verify the two-round prompt, parser and mechanics without loading a second model."""
    out = RUN / "checks" / str(time.time_ns())
    out.mkdir(parents=True)
    os.environ["TURBORUA_LOG_DIR"] = str(out)
    from .agent import PromptProbe, Request

    req = Request(model)
    probe = PromptProbe(req.t)
    result = await req.one(0, probe, out / "prompt", str(step))
    assert probe.n == 2 and not result["success"]
    assert result["turns"] == 1 and result["assistant_turns"] == 2 and result["reason"] == "parse"
    assert result["thinking_tokens"] == 0 and result["answer_tokens"] > 0
    save(out / "check.json", dict(complete=True, turns=probe.n))


def barrier(parts, letter, seconds):
    deadline = time.monotonic() + seconds
    with selectors.DefaultSelector() as selector:
        for gpu, (_, read_fd, _) in parts.items():
            selector.register(read_fd, selectors.EVENT_READ, gpu)
        while selector.get_map():
            hits = selector.select(max(0, deadline - time.monotonic()))
            if not hits:
                raise TimeoutError(f"Worker barrier {letter!r} timed out")
            for entry, _ in hits:
                if os.read(entry.fd, 1) != letter:
                    raise RuntimeError(f"GPU {entry.data} failed at barrier. See worker.log.")
                selector.unregister(entry.fd)


def evaluate(todo, step):
    mem = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).split()
    if len(mem) != 8 or max(map(int, mem)) > 1024:
        raise RuntimeError("The reference driver expects eight available GPUs")
    if subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip():
        raise RuntimeError("GPUs are busy")
    attempt = time.time_ns()
    folder = RUN / str(step) / f"attempt-{attempt}"
    slots = min(CONFIG["sessions_per_replica"], max(1, (len(todo) + 7) // 8))
    parts = {}
    try:
        for gpu in range(min(8, len(todo))):
            dest = folder / f"gpu-{gpu}"
            dest.mkdir(parents=True)
            read_fd, write_fd = os.pipe()
            gate, send = os.pipe()
            args = [step, gpu, write_fd, gate, slots, todo[gpu], attempt]
            with (dest / "worker.log").open("x") as log:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        "eval.worker",
                        *map(str, args),
                    ],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                    pass_fds=(write_fd, gate),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            os.close(write_fd)
            os.close(gate)
            parts[gpu] = (proc, read_fd, send)
        barrier(parts, b"R", 1200)
        probes = [read(folder / f"gpu-{gpu}" / "ready.json") for gpu in parts]
        assert all(
            p["images"] == 2 and p["calls"] == 1 and p["temperature"] == 0 and p["think"] is False
            for p in probes
        )
        save(folder / "preflight.json", probes)
        for _, _, send in parts.values():
            os.write(send, b"G")
        barrier(parts, b"S", 600)
        codes = {gpu: proc.wait() for gpu, (proc, _, _) in parts.items()}
        save(folder / "exits.json", codes)
        if any(codes.values()):
            raise RuntimeError(f"Worker failed. Review worker.log, then resume unchanged RUN: {codes}")
    finally:
        for proc, read_fd, send in parts.values():
            os.close(read_fd)
            os.close(send)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def check_selection(path, selection):
    if path.exists() and read(path).get("selection") != selection:
        raise ValueError("Run selection changed. Choose another RUN.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--dry-run", action="store_true", help="Check the panel without touching GPUs")
    opt.add_argument("--run", action="store_true", help="Run the benchmark on an idle eight-GPU node")
    parser.add_argument("--panel", choices=("400", "2000"), default="2000")
    parser.add_argument(
        "--cases",
        help="Subset of the full panel: row IDs or suite:task:trial entries",
    )
    args = parser.parse_args()
    try:
        filename = "libero_all.json" if args.panel == "2000" else "subset_400.json"
        runtime.set_panel(CONFIG["panel_sha256"][filename])
        requested = requested_step()
        keys = [key(row) for row in official()]
        selection = select(args.cases, keys)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not args.run:
        preview = dict(
            episodes=len(keys),
            sha256=sha(runtime.EPISODES),
            temperature=CONFIG["temperature"],
            thinking=CONFIG["thinking"],
            dry_run=True,
            checks=["panel"],
            gpu_execution=False,
        )
        if os.environ.get("MODEL"):
            try:
                model = inspect_model(os.environ["MODEL"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                parser.error(str(exc))
            preview["checks"].append("checkpoint")
            preview["checkpoint"] = {k: model[k] for k in ("step", "step_source", "sha")}
        elif requested is not None:
            preview["requested_step_unverified"] = requested
        if selection:
            preview.update(
                **selection,
                episodes=len(selection["case_indices"]),
                cases=starts(selection, keys),
                seed=CONFIG["seed"],
                simulator_seed=CONFIG["simulator_seed"],
            )
        print(json.dumps(preview, indent=2))
        return
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags to retain protocol assertions")
    if not all(os.environ.get(k) for k in ("MODEL", "RUN", "TURBORUA_ROOT", "WORK_DIR")):
        parser.error("Use the eval/eval_libero.sh wrapper")
    if RUN.exists() and any(RUN.iterdir()) and not (RUN / "checked.json").is_file():
        raise FileExistsError("Use a new RUN directory or a compatible previous run")
    check_selection(RUN / "checked.json", selection)
    config = audit()
    (label,) = config["models"]
    step = int(label)
    if selection:
        config["selection"] = selection
    RUN.mkdir(parents=True, exist_ok=True)
    with exclusive(RUN / "main.lock", True):
        checked = RUN / "checked.json"
        if checked.exists() and read(checked) != config:
            raise ValueError("Run identity changed. Choose another RUN.")
        if not checked.exists():
            save(checked, config)
        (RUN / label).mkdir(exist_ok=True)
        receipt = RUN / ("subset-complete.json" if selection else "complete.json")
        if receipt.exists():
            from .analyze import verify_run

            verify_run(RUN, runtime.EPISODES, keys, selection)
            print(json.dumps(read(receipt), indent=2))
            return
        todo = begin(step)
        if todo:
            # Check the templating path with CUDA hidden, before worker GPU assignment.
            previous = os.environ.get("CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            try:
                asyncio.run(preflight(config["models"][label]["path"], step))
            finally:
                if previous is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = previous
            evaluate(todo, step)
        finish(step)


if __name__ == "__main__":
    main()
