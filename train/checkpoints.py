"""Validate initialization and recover interrupted multimodal saves without deleting data."""

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .recipe import (
    RANKS,
    REPO,
    SRC,
    check_model,
    end_step,
    language_signature,
    load,
    save,
    select,
    sha,
    signature,
)


def install_plan_callback(trainer, backend, callback):
    """One loader spans a planned segment. Its epoch count is not a dataset pass."""
    trainer.remove_callback(backend.EpochExport)
    trainer.add_callback(callback)


def _special_token(value):
    return value["content"] if isinstance(value, dict) else value


def _template(folder, settings):
    path = folder / "chat_template.jinja"
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    value = settings.get("chat_template")
    if isinstance(value, list):
        value = {item["name"]: item["template"] for item in value}
    if isinstance(value, dict):
        value = value.get("default")
    return value.strip() if value else None


def check_initialization(base, model):
    """Require the pinned release export or compatible custom tokenizer semantics."""
    if model.resolve() == base.resolve():
        return
    # Transformers' Qwen processor rewrites the pre-tokenizer and adds audio special
    # tokens on export. Only the exact two pinned tokenizers get this exception.
    official = load(REPO / "train/configs/base_model.json")["sha256"]["tokenizer.json"]
    exported = load(REPO / "dataset/model_manifest.json")["tokenizer.json"]
    if sha(base / "tokenizer.json") != official or sha(model / "tokenizer.json") != exported:
        left, right = (load(p / "tokenizer.json") for p in (base, model))
        # Tokenizers can reserialize the same merge table as pairs rather than strings.
        for tokenizer in (left, right):
            spec = tokenizer.get("model", {})
            if "merges" in spec:
                spec["merges"] = [" ".join(v) if isinstance(v, list) else v for v in spec["merges"]]
        for field in ("model", "normalizer", "pre_tokenizer", "post_processor", "decoder"):
            if left.get(field) != right.get(field):
                raise ValueError(f"Initialization tokenizer differs from the base in {field}")
        if not left.get("model", {}).get("vocab"):
            raise ValueError("The base tokenizer has no vocabulary")

        def additions(tokenizer):
            return sorted(tokenizer.get("added_tokens", []), key=lambda token: token["id"])

        if additions(left) != additions(right):
            raise ValueError("Initialization added-token IDs or flags differ from the base")
    left, right = (load(p / "config.json") for p in (base, model))
    for field in (
        "model_type",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ):
        if left.get(field) != right.get(field):
            raise ValueError(f"Initialization {field} differs from the base")
    for field in ("vocab_size", "bos_token_id", "eos_token_id", "pad_token_id"):
        a, b = (config["text_config"].get(field, config.get(field)) for config in (left, right))
        if a != b:
            raise ValueError(f"Initialization text {field} differs from the base")
    left, right = (load(p / "tokenizer_config.json") for p in (base, model))
    for field in ("bos_token", "eos_token", "pad_token", "unk_token"):
        if _special_token(left.get(field)) != _special_token(right.get(field)):
            raise ValueError(f"Initialization {field} differs from the base")
    # The worker installs the project template before training. Base-model
    # exports may carry their stock template, or omit the sidecar entirely.
    project = (SRC / "turborua/models/qwen3_5/chat_template.jinja").read_text(encoding="utf-8").strip()
    if _template(model, right) not in (None, project, _template(base, left)):
        raise ValueError("Unknown chat template in the initialization model")


def _digests(folder, paths):
    if any(not path.is_file() or not path.stat().st_size for path in paths):
        raise ValueError(f"Incomplete checkpoint at {folder}")
    # Only rank zero writes receipts. Verification runs once in the launcher.
    with ThreadPoolExecutor(max_workers=4) as pool:
        return {p.relative_to(folder).as_posix(): h for p, h in zip(paths, pool.map(sha, paths))}


def _model_hashes(ck, step):
    """Bind the exported model to its tokenizer, processor and trainer metadata."""
    check_model(ck)
    actual = load(ck / "trainer_state.json")["global_step"]
    if type(actual) is not int or actual != step:
        raise ValueError(f"Trainer step differs from checkpoint step {step} at {ck}")
    index = ck / "model.safetensors.index.json"
    expected = set(load(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    weights = sorted(ck.glob("*.safetensors"))
    if {p.name for p in weights} != expected:
        raise ValueError(f"Unexpected set of model weights at {ck}")
    metadata = [
        path
        for path in sorted(ck.iterdir())
        if path.suffix in {".json", ".jinja", ".txt"} and path.name != "ready.json"
    ]
    return _digests(ck, weights + metadata)


def _resume_hashes(ck, step):
    """Check the training state separately so a parent can be used after pruning it."""
    tag = f"global_step{step}"
    if (ck / "latest").read_text().strip() != tag:
        raise ValueError("Trainer and ZeRO step disagree")
    shards = sorted((ck / tag).glob("*optim_states.pt"))
    if len(shards) != RANKS:
        raise ValueError(f"Expected {RANKS} optimizer shards at {ck}")
    required = shards + [ck / "scheduler.pt", ck / tag / "mp_rank_00_model_states.pt"]
    required.extend(ck / f"rng_state_{rank}.pth" for rank in range(RANKS))
    return _digests(ck, required)


def commit_checkpoint(ck, stage, step, **extra):
    """Publish ready.json atomically after reading the complete checkpoint."""
    ready = dict(stage=stage, step=step, model_sha256=_model_hashes(ck, step), **extra)
    if stage == "language":
        ready["signature"] = language_signature()
    else:
        ready["resume_sha256"] = _resume_hashes(ck, step)
    save(ck / "ready.json", ready)
    return ready


def _verify_model(ck, stage, step):
    receipt = ck / "ready.json"
    if not receipt.is_file():
        raise FileNotFoundError(f"Run the previous stage first. Missing {receipt}")
    ready = load(receipt)
    if ready.get("stage") != stage or type(ready.get("step")) is not int or ready["step"] != step:
        raise ValueError(f"Expected {stage} checkpoint at step {step} in {receipt}")
    if not ready.get("model_sha256"):
        raise ValueError(f"Missing model SHA-256 in {receipt}. Use a verified export or a fresh run.")
    if ready["model_sha256"] != _model_hashes(ck, step):
        raise ValueError(f"Model weights or metadata checksum mismatch at {ck}")
    return ready


def check_parent(ck, child):
    """A default handoff requires the final checkpoint of the current parent course."""
    stage = "visual" if child == "visual_sft" else "language"
    step = end_step(stage)
    ready = _verify_model(ck, stage, step)
    if stage == "language":
        if ready.get("signature") != language_signature():
            raise ValueError("Parent language course or base differs")
    else:
        expected = dict(stage=stage, step=step, signature=signature(), next=None)
        if load(ck / "course_state.json") != expected:
            raise ValueError("Parent visual checkpoint has a different course or unfinished plan")


def check_custom_model(ck):
    """Allow standalone HF exports, but never skip a local checkpoint's integrity check."""
    if (ck / "ready.json").is_file():
        ready = load(ck / "ready.json")
        if ready.get("stage") not in ("language", "visual", "visual_sft"):
            raise ValueError(f"Unrecognized checkpoint at {ck}")
        _verify_model(ck, ready["stage"], ready.get("step"))
    elif (ck / "course_state.json").exists():
        raise ValueError(f"Uncommitted checkpoint at {ck}")
    else:
        check_model(ck)


def _check_save(ck, stage, step):
    expected = select(stage, step + 1)
    state = load(ck / "course_state.json")
    if state != dict(stage=stage, step=step, signature=signature(), next=expected):
        raise ValueError("Checkpoint stage, plan, inputs or next batch differ")
    ready = _verify_model(ck, stage, step)
    if ready.get("next_lr") != expected["lr"]:
        raise ValueError("Checkpoint was not committed with the expected next rate")
    if ready.get("resume_sha256") != _resume_hashes(ck, step):
        raise ValueError(f"Training state checksum mismatch at {ck}")


def _persist(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def resume_run(run, stage, start, *, recover=False):
    """Preserve an uncommitted tail only when the latest completed save is intact."""
    ck = run / "ckpt" / f"checkpoint-{start}"
    _check_save(ck, stage, start)
    incomplete = []
    for path in sorted(ck.parent.glob("checkpoint-*")):
        suffix = path.name.removeprefix("checkpoint-")
        if path.is_symlink() or not path.is_dir() or not suffix.isdecimal():
            raise ValueError(f"Unexpected checkpoint entry at {path}")
        if int(suffix) <= start:
            continue
        if (path / "ready.json").exists():
            raise ValueError(
                f"A newer completed checkpoint exists at {path}. Resume from that checkpoint."
            )
        incomplete.append(path)
    log = run / "steps.jsonl"
    if log.is_symlink():
        raise ValueError("Refusing to repair a linked log")
    original = log.read_bytes()
    lines = original.splitlines(keepends=True)
    if len(lines) < start:
        raise ValueError("Step log ends before the requested checkpoint")
    for i, line in enumerate(lines[:start], 1):
        row = json.loads(line)
        if (row["stage"], row["step"], row["lr"]) != (stage, i, select(stage, i)["lr"]):
            raise ValueError(f"Log conflicts with the saved plan at step {i}")
    prefix = b"".join(lines[:start])
    if not prefix.endswith(b"\n"):
        prefix += b"\n"
    if not incomplete and prefix == original:
        return
    if not recover:
        raise ValueError(
            "Uncommitted log or incomplete checkpoints. Use --resume with --recover to preserve them and resume."
        )
    destination = run / "recovery"
    if destination.is_symlink():
        raise ValueError("Refusing to write into a linked recovery directory")
    destination.mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(dir=destination, prefix=f"after-{start}-"))
    _persist(backup / log.name, original)
    _persist(backup / "prefix.tmp", prefix)
    save(
        backup / "manifest.json", dict(stage=stage, step=start, incomplete=[p.name for p in incomplete])
    )
    print("Preserving the original log and unfinished saves at", backup, flush=True)
    for path in incomplete:
        path.rename(backup / path.name)
    (backup / "prefix.tmp").replace(log)
    return backup
