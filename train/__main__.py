"""Plan a single-node training stage. The default is an offline CPU dry run."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

from . import language
from .audit import check_inputs, loss_audit
from .checkpoints import check_custom_model, check_initialization, check_parent, resume_run
from .recipe import (
    BASE,
    CACHE,
    EX,
    FEATURE_BYTES,
    FEATURES,
    LANG,
    PLANS,
    REPO,
    SRC,
    WORK,
    cfg,
    check_features,
    check_source,
    checkpoints,
    end_step,
    feature_parts,
    load,
    match,
    model_path,
    plan_file,
    reference_rate,
    run_path,
    save,
    select,
)
from .verify import runtime_report, verify_base


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("stage", choices=["language", "features", "visual", "sft"])
    p.add_argument("--init-model", help="Optional local checkpoint for a fresh multimodal stage")
    p.add_argument(
        "--custom-base",
        action="store_true",
        help="Use an alternate local base without reference file checksums",
    )
    p.add_argument("--until", type=int, help="Inclusive final update, preserving the full LR sequence")
    p.add_argument("--resume", type=int, default=0, help="Last completed update in this run")
    p.add_argument(
        "--recover",
        action="store_true",
        help="With --resume, preserve and isolate logs and partial saves after the last completed step",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Print the plan and commands only (default)"
    )
    mode.add_argument("--execute", action="store_true", help="Run on eight visible local GPUs")
    args = p.parse_args(argv)
    stage = "visual_sft" if args.stage == "sft" else args.stage
    os.environ.pop("RUNUP_INIT_MODEL", None)
    if args.init_model:
        if stage in ("features", "language") or args.resume:
            p.error("--init-model is for a fresh visual or SFT stage")
        os.environ["RUNUP_INIT_MODEL"] = args.init_model
    if stage in ("features", "language"):
        if args.resume or args.until is not None:
            p.error("--resume and --until apply only to visual and sft")
    if args.recover and not args.resume:
        p.error("--recover requires --resume STEP")
    end = end_step(stage)
    stop = end if args.until is None else args.until
    if end and not 0 <= args.resume < stop <= end:
        p.error(f"Expected 0 <= resume < until <= {end}")
    if args.execute and WORK.is_relative_to(REPO):
        p.error("Choose a WORK_DIR outside this checkout")
    return stage, args.resume, stop, args.execute, args.recover, args.custom_base


def commands(stage, start, stop):
    python = [sys.executable, "-B", "-m"]
    launcher = python + ["torch.distributed.run", "--standalone", "--nproc_per_node=8", "--module"]
    worker = "train."
    if stage == "features":
        return [launcher + [worker + "features"]]
    run = run_path(stage)
    src = run / "ckpt" / f"checkpoint-{start}" if start else model_path(stage)
    lang = stage == "language"
    command = launcher + [
        worker + ("language" if lang else "multimodal"),
        "--model",
        str(src),
        "--data-dir",
        str(LANG if lang else EX),
        "--run",
        str(run),
        "--sources",
        "synthetic" if lang else "combined",
        "--pack-episodes",
    ]
    if lang:
        return [command + ["--stop-after-epoch", "1"], python + [worker + "language", "--verify"]]
    return [command]


def describe(stage, start, stop):
    if stage == "features":
        index = FEATURES / "index.json"
        n = len(load(index)) if index.is_file() else None
        return dict(
            stage=stage,
            images=n,
            bytes=n * FEATURE_BYTES if n is not None else None,
            bytes_per_image=FEATURE_BYTES,
            output=str(FEATURES),
        )
    ready = (LANG / "language.json" if stage == "language" else plan_file(stage)).is_file()
    if not ready:
        rates = [
            language.lr(i - 1) if stage == "language" else reference_rate(stage, i)
            for i in range(start + 1, stop + 1)
        ]
        return dict(
            stage=stage,
            plan="reference configuration",
            updates=[start + 1, stop],
            output=str(run_path(stage)),
            answers=(stop - start) * cfg["answers_per_step"],
            lr_first=rates[0],
            lr_peak=max(rates),
            lr_last=rates[-1],
            checkpoints=checkpoints(stage, start, stop),
        )
    if stage == "language":
        rows = language.course()[2]
        items = [
            (r["input_tokens"], r["supervised_tokens"], r["actions"], language.lr(i))
            for i, r in enumerate(rows)
        ]
    else:
        rows = [select(stage, i) for i in range(start + 1, stop + 1)]
        items = [(r["tokens"], r["labels"], r["answers"], r["lr"]) for r in rows]
    tokens, labels, answers, rates = zip(*items)
    return dict(
        stage=stage,
        updates=[start + 1, stop],
        output=str(run_path(stage)),
        input_tokens=sum(tokens),
        labels=sum(labels),
        answers=sum(answers),
        lr_first=rates[0],
        lr_peak=max(rates),
        lr_last=rates[-1],
        checkpoints=checkpoints(stage, start, stop),
    )


def check_run(stage, start, *, recover=False):
    """Resume in place only when log, plan and latest complete checkpoint agree."""
    run = run_path(stage)
    if not start:
        if run.exists() and any(run.iterdir()):
            raise ValueError(
                f"Run already exists at {run}. Choose a new workspace or resume explicitly."
            )
        return
    return resume_run(run, stage, start, recover=recover)


def preflight(stage, start, *, recover=False, custom_base=False):
    check_source()
    identity = verify_base(BASE, custom=custom_base)
    metadata = (LANG if stage == "language" else PLANS) / "preparation.json"
    if metadata.is_file():
        record = load(metadata)
        match(BASE / "tokenizer.json", record["tokenizer_sha256"])
        match(SRC / "turborua/models/qwen3_5/chat_template.jinja", record["template_sha256"])
    if stage == "language":
        language.course()
    else:
        stages = loss_audit()
        if stage != "features" and ("visual" if stage == "visual" else "sft") not in stages:
            raise ValueError(f"No plan prepared for {stage}")
        check_inputs()
    if stage == "features":
        missing = next((s for s in load(CACHE / "images.json") if not (EX / s).is_file()), None)
        if missing:
            raise FileNotFoundError(EX / missing)
        needed = 0
        for src, dst in feature_parts():
            frames = load(src)
            for r in range(8):
                if not (dst / f"checked{r}.json").is_file():
                    needed += len(frames[r::8]) * FEATURE_BYTES
        FEATURES.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(FEATURES).free < needed:
            raise OSError(f"Feature extraction requires {needed} additional bytes")
        return identity
    if stage != "language":
        check_features()
        assert (BASE / "tokenizer_config.json").exists()
        if not start:
            model = model_path(stage)
            if os.getenv("RUNUP_INIT_MODEL"):
                check_custom_model(model)
                check_initialization(BASE, model)
            else:
                check_parent(model, stage)
    check_run(stage, start, recover=recover)
    run_path(stage).mkdir(parents=True, exist_ok=True)
    return identity


def main(argv=None):
    stage, start, stop, execute, recover, custom_base = parse(argv)
    profile = os.getenv("RUNUP_TRAIN_PROFILE") or "training"
    if profile not in ("training", "upstream"):
        raise SystemExit("RUNUP_TRAIN_PROFILE must be training or upstream")
    sequence = commands(stage, start, stop)
    summary = describe(stage, start, stop)
    summary.update(
        runtime_profile=profile,
        training_seed=cfg["training_seed"],
        base_verification="custom" if custom_base else "reference",
    )
    print(json.dumps(summary, indent=2))
    print(f"TRAIN_STAGE={stage} FROM_STEP={start} UNTIL={stop}")
    for command in sequence:
        print(shlex.join(command))
    if recover:
        print("Recovery requested. Only an explicit execution can archive unfinished output.")
    if not execute:
        print("Dry run only. Assets and GPU environment are checked on execution.")
        return
    import fcntl

    # Check even direct Python invocations before touching run state or recovering a checkpoint.
    runtime = runtime_report(profile, full=True)
    if runtime["differences"]:
        raise SystemExit(
            f"Runtime mismatch for {profile} under {sys.executable}. "
            f"Run bash scripts/install.sh {profile}-check. "
            + json.dumps(runtime["differences"], sort_keys=True)
        )
    from .verify import check_devices, check_upstream

    runtime["upstream"] = check_upstream()
    check_devices()
    locks = WORK / "runs"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = preflight(stage, start, recover=recover, custom_base=custom_base)
        receipts = locks / "provenance"
        receipts.mkdir(exist_ok=True)
        receipt = receipts / f"{stage}-{time.time_ns()}.json"
        save(
            receipt,
            dict(
                stage=stage,
                start=start,
                stop=stop,
                training_seed=cfg["training_seed"],
                base=identity,
                runtime=runtime,
                interpreter=sys.executable,
            ),
        )
        print("Preflight receipt", receipt, flush=True)
        env = dict(
            os.environ,
            PYTHON_EXEC=sys.executable,
            PYTHONNOUSERSITE="1",
            WORK_DIR=str(WORK),
            BASE_MODEL=str(BASE),
            TRAIN_STAGE=stage,
            FROM_STEP=str(start),
            UNTIL=str(stop),
            PYTHONPATH=os.pathsep.join(filter(None, [str(SRC), str(REPO), os.getenv("PYTHONPATH")])),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
        )
        for command in sequence:
            subprocess.run(command, cwd=REPO, env=env, check=True)
        if stage == "features":
            check_features()


if __name__ == "__main__":
    main()
