"""Reconstruct or summarize the single-session measurement without importing CUDA."""

import argparse
import json
import math
import os
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from .protocol import PANELS, ROOT, SUITES, panel, read, sha

REFERENCE = ROOT / "eval/configs/latency.json"
DRAWER = 1657
STEP = 2560


def check(condition, message):
    if not condition:
        raise ValueError(message)


def points(n):
    check(n >= 4, "Each selected episode needs at least four turns")
    return 0, n // 4, n // 2, n - 1


def sample(env):
    suite, task, trial = env
    return f"{SUITES[suite].lower()}-{task:02d}-{trial:02d}"


def reference():
    """Preserve historical order before the random shuffle, independent of panel ordering."""
    spec = read(REFERENCE)
    full = panel(PANELS / "libero_all.json")
    prior = set(panel(PANELS / "subset_400.json"))
    rows = [dict(zip(spec["columns"], row, strict=True)) for row in spec["rows"]]
    groups = defaultdict(list)
    for row in rows:
        i = row["case"]
        key = row["suite"], row["task"], row["trial"]
        check(0 <= i < len(full) and full[i] == key and key not in prior, f"Invalid start {key}")
        groups[key].append(row)
    starts = []
    files = {"results.jsonl"}
    for suite in SUITES:
        for task in range(10):
            for half in (0, 1):
                (entry,) = (g for g in groups if g[:2] == (suite, task) and g[2] // 25 == half)
                part = groups[entry]
                n = part[0]["total_turns"]
                check(all(r["total_turns"] == n for r in part), f"Inconsistent lengths for {entry}")
                check([r["turn"] - 1 for r in part] == list(points(n)), f"Incorrect turns for {entry}")
                slug = sample(entry)
                files.update((f"states/{slug}.npz", f"traces/{slug}.json"))
                starts.append(dict(index=part[0]["case"], sample=slug, n=n, points=part))
    check(len(groups) == 80 and sum(s["n"] for s in starts) == 1299, "Invalid timing panel")
    check(files == set(spec["sha256"]), "Invalid archive file list")
    return starts


def archive_check(archive):
    starts = reference()
    for name, digest in read(REFERENCE)["sha256"].items():
        check(sha(archive / name) == digest, f"Archive checksum mismatch for {name}")
    results = {}
    for line in (archive / "results.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        check(row["sample"] not in results, "Duplicate archived result")
        results[row["sample"]] = row
    full = panel(PANELS / "libero_all.json")
    check(set(results) == set(map(sample, full)), "Archive does not cover the full panel")
    prior = set(panel(PANELS / "subset_400.json"))
    for start in starts:
        suite, task, trial = full[start["index"]]
        half = trial // 25
        center = 12 + 25 * half
        valid = [
            i
            for i in range(25 * half, 25 * (half + 1))
            if (suite, task, i) not in prior and results[sample((suite, task, i))]["turns"] >= 4
        ]
        check(min(valid, key=lambda i: (abs(i - center), i)) == trial, "Incorrect selected trial")
        slug = start["sample"]
        trace = read(archive / "traces" / f"{slug}.json")
        check(
            trace["sample"] == slug and len(trace["turns"]) == results[slug]["turns"] == start["n"],
            f"Wrong trace length for {slug}",
        )
        check(all(len(t["calls"]) == 1 for t in trace["turns"]), f"Missing action in {slug}")
    return starts


def summarize(rows):
    """Apply the same inclusion rule to measured and historical rows, including changed outputs."""
    expected = {(r["case"], r["turn"]) for s in reference() for r in s["points"]}
    actual = {(r["case"], r["turn"]) for r in rows}
    check(expected == actual and len(rows) == len(expected), "Incomplete or duplicate timing sample")
    for r in rows:
        total = sum(r[k] for k in ("prepare_ms", "request_ms", "parse_ms"))
        check(
            math.isclose(total, r["decision_ms"], abs_tol=0.00021, rel_tol=0), "Timing boundaries differ"
        )
        check(r["same_output_ids"] in (0, 1), "Invalid response comparison")
    out = dict(decisions=len(rows), identical_token_sequences=sum(r["same_output_ids"] for r in rows))
    for k in ("prepare_ms", "request_ms", "parse_ms", "decision_ms"):
        seq = sorted(r[k] for r in rows)
        check(all(math.isfinite(x) and x >= 0 for x in seq), f"Invalid {k}")
        out[k] = dict(
            mean=statistics.mean(seq),
            median=statistics.median(seq),
            p95=seq[math.ceil(0.95 * len(seq)) - 1],
        )
    return out


def cli():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    groups = p.add_subparsers(dest="kind", required=True)
    for kind, flags in (
        ("latency", ("check", "download", "prepare", "summarize")),
        ("drawer", ("render",)),
    ):
        entry = groups.add_parser(kind, allow_abbrev=False)
        modes = entry.add_mutually_exclusive_group()
        for mode in ("dry-run", "run", *flags):
            modes.add_argument("--" + mode, dest="mode", action="store_const", const=mode)
        entry.set_defaults(mode="dry-run")
    args = p.parse_args()
    spec = read(REFERENCE)
    starts = reference()
    archive = Path(os.environ["EVAL_ARCHIVE"])
    inputs = Path(os.environ["LATENCY_INPUTS"])
    run = Path(os.environ["RUN"])
    for path in (archive, inputs, run):
        if not path.is_absolute() or path.resolve().is_relative_to(ROOT):
            p.error("Use absolute workspace paths outside the source tree")
    if args.mode == "dry-run":
        from .launch import inspect_model, requested_step

        if requested_step() not in (None, STEP):
            p.error(f"The released single-session policy requires step {STEP}")
        model = Path(os.environ["MODEL"])
        checks = ["panel", "timing_manifest"]
        if os.environ.get("RUNUP_MODEL_EXPLICIT") or model.exists():
            if not model.is_absolute():
                p.error("Use an absolute MODEL path")
            result = inspect_model(model)
            expected = read(ROOT / "dataset/model_manifest.json")["model.safetensors"]
            check(result["step"] == STEP and result["sha"] == expected, "Use the published policy")
            checks.append("checkpoint")
        info = dict(
            dry_run=True,
            checks=checks,
            step=STEP,
            mode=args.kind,
            gpu_count=1,
            in_flight=1,
            temperature=0,
            thinking=False,
            model=os.environ["MODEL"],
            output=str(run),
        )
        if args.kind == "latency":
            info.update(
                starts=len(starts),
                turns=sum(r["n"] for r in starts),
                measurements=320,
                archive=str(archive),
                inputs=str(inputs),
            )
        else:
            info.update(index=DRAWER, sample=sample(panel(PANELS / "libero_all.json")[DRAWER]), hz=20)
    elif args.mode == "summarize":
        info = dict(source="recorded reference", **summarize([r for s in starts for r in s["points"]]))
    elif args.mode in ("check", "download", "prepare"):
        if args.mode == "download":
            subprocess.run(
                [
                    "hf",
                    "download",
                    spec["dataset"],
                    *spec["sha256"],
                    "--repo-type",
                    "dataset",
                    "--revision",
                    spec["revision"],
                    "--local-dir",
                    str(archive),
                ],
                check=True,
            )
        info = dict(verified_starts=len(archive_check(archive)), files=len(spec["sha256"]))
        if args.mode == "prepare":
            from .latency_media import prepare

            prepare(archive, inputs, starts)
            info.update(inputs=str(inputs))
    elif args.mode == "render":
        from .latency_media import render

        info = render(run)
    else:
        import asyncio

        from .latency_engine import execute

        info = asyncio.run(execute(args.kind, inputs, starts))
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli()
