"""Check the released training record or compare a local run against its 2,656 updates."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from .recipe import REPO, reference_rate, run_path

HEADER = "stage,step,input_tokens,supervised_tokens,lr,merger_lr,reference_loss,replay_loss".split(",")
FULL_STEPS = {"language": 32, "visual": 64, "visual_sft": 2560}
RECORD = REPO / "dataset/records/training.csv"
RECORD_SHA256 = "a9711d735798bbf5f79965526f6a23dad7437ff46a0680cedb0ffe12513a8d6b"


# Numerical tolerances for block mean and largest absolute loss errors.
LIMITS = {"language": (0.02, 0.08), "visual": (0.05, 0.20), "visual_sft": (0.03, 0.10)}


def _summary(reference, local, stage):
    mean_limit, peak_limit = LIMITS[stage]
    errors = [abs(i - j) for i, j in zip(reference, local, strict=True)]
    windows = [fmean(errors[i : i + 64]) for i in range(0, len(errors), 64)]
    worst = max(errors)
    failures = []
    if max(windows) > mean_limit:
        failures.append("block_mae")
    if worst > peak_limit:
        failures.append("peak_error")
    if min(local) == max(local) and min(reference) != max(reference):
        failures.append("constant_loss")
    x, y = fmean(reference), fmean(local)
    a = [v - x for v in reference]
    b = [v - y for v in local]
    denom = math.hypot(*a) * math.hypot(*b)
    return {
        "steps": len(local),
        "reference_mean": x,
        "local_mean": y,
        "mae": fmean(errors),
        "max_abs_error": worst,
        "largest_error_step": errors.index(worst) + 1,
        "max_block_mae": max(windows),
        "block_mae_limit": mean_limit,
        "peak_error_limit": peak_limit,
        "failures": failures,
        "passed": not failures,
        "pearson": max(-1.0, min(1.0, math.fsum(i * j for i, j in zip(a, b)) / denom))
        if denom
        else None,
    }


def _check_step(stage, step, ref, row):
    if ref["stage"] != stage or ref["step"] != str(step) or None in ref:
        raise ValueError("unexpected CSV stage, step or number of columns")
    if not isinstance(row, dict) or row.get("stage", stage) != stage:
        raise ValueError("wrong log stage or invalid record")
    if type(row.get("step")) is not int or row["step"] != step:
        raise ValueError("missing or out-of-order log step")
    for key, column in (("tokens", "input_tokens"), ("supervised", "supervised_tokens")):
        expected = int(ref[column])
        if type(row.get(key)) is not int or row[key] != expected or expected <= 0:
            raise ValueError(f"{key} expected {expected}, got {row.get(key)}")
    if row["supervised"] > row["tokens"]:
        raise ValueError("supervised token count exceeds input length")

    rates = {"lr": "lr"}
    if stage == "language":
        if ref["merger_lr"] != "":
            raise ValueError("language merger_lr must be blank")
        if "actual_lr" in row:
            rates["actual_lr"] = "lr"
    else:
        rates["merger_lr"] = "merger_lr"
    for key, column in rates.items():
        expected = float(ref[column])
        value = row.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or min(value, expected) < 0:
            raise ValueError(f"invalid {key}")
        if not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{key} expected {expected}, got {value}")
    reference = float(ref["reference_loss"])
    loss = row.get("loss")
    if type(loss) not in (float, int) or not all(map(math.isfinite, (loss, reference))):
        raise ValueError("expected finite losses")
    if min(loss, reference) < 0:
        raise ValueError("negative cross entropy")
    return reference, loss


def _language_rate(step):
    """The released run stopped after 32 updates of a fixed 64-step schedule."""
    horizon = 64
    warmup = math.ceil(0.05 * horizon)
    n = step - 1  # The log records the rate before the optimizer update.
    if n < warmup:
        return 1e-5 * (n / warmup)
    progress = (n - warmup) / (horizon - warmup)
    return 1e-5 * 0.5 * (1 + math.cos(math.pi * progress))


def full_record():
    """Read the released CSV and check the stage boundaries and learning rates."""
    if hashlib.sha256(RECORD.read_bytes()).hexdigest() != RECORD_SHA256:
        raise ValueError("Main training record SHA-256 mismatch")
    with RECORD.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        result = {}
        for stage, n in FULL_STEPS.items():
            result[stage] = block = []
            for step in range(1, n + 1):
                row = next(rows, None)
                if not row or (row["stage"], row["step"]) != (stage, str(step)):
                    raise ValueError(f"Missing or misplaced training record at {stage} {step}")
                rate = _language_rate(step) if stage == "language" else reference_rate(stage, step)
                if not math.isclose(float(row["lr"]), rate, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Unexpected learning rate at {stage} {step}")
                if stage != "language" and not math.isclose(
                    float(row["merger_lr"]), rate / 2, rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"Unexpected merger learning rate at {stage} {step}")
                for field in ("seconds", "reference_loss", "grad_norm"):
                    if not 0 < float(row[field]) < math.inf:
                        raise ValueError(f"Invalid {field} at {stage} {step}")
                if int(row["answers"]) != 64 or not 0 < int(row["supervised_tokens"]) <= int(
                    row["input_tokens"]
                ):
                    raise ValueError(f"Invalid batch counts at {stage} {step}")
                block.append(row)
        if next(rows, None) is not None:
            raise ValueError("Extra main training records")
    return result


def report():
    stages = {}
    for stage, rows in full_record().items():
        seconds = math.fsum(float(x["seconds"]) for x in rows)
        stages[stage] = dict(
            updates=len(rows),
            seconds=seconds,
            gpu_hours=seconds * 8 / 3600,
            mean_loss=fmean(float(x["reference_loss"]) for x in rows),
            **{
                key: sum(int(x[key]) for x in rows)
                for key in ("answers", "input_tokens", "supervised_tokens")
            },
        )
    seconds = math.fsum(x["seconds"] for x in stages.values())
    return dict(stages=stages, gpus=8, seconds=seconds, gpu_hours=seconds * 8 / 3600)


def compare(*, export=None):
    """Validate every logged step against the bundled reference before exporting."""
    results = {}
    measured = []
    for stage, rows in full_record().items():
        reference, local = [], []
        with (run_path(stage) / "steps.jsonl").open(encoding="utf-8") as log:
            for step, ref in enumerate(rows, 1):
                line = log.readline()
                if not line:
                    raise ValueError(f"{stage} step {step} missing in steps.jsonl")
                try:
                    entry = json.loads(line)
                    expected, observed = _check_step(stage, step, ref, entry)
                    actions = int(ref["answers"]) * (step if stage == "language" else 1)
                    if entry.get("actions") != actions:
                        raise ValueError("wrong supervised action count")
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"{stage} step {step}: {exc}") from exc
                if export is not None:
                    measured.append(
                        dict(
                            stage=stage,
                            step=step,
                            input_tokens=entry["tokens"],
                            supervised_tokens=entry["supervised"],
                            lr=entry["lr"],
                            merger_lr=entry.get("merger_lr", ""),
                            reference_loss=expected,
                            replay_loss=observed,
                        )
                    )
                reference.append(expected)
                local.append(observed)
            if log.readline():
                raise ValueError(f"extra log steps after {stage} step {len(rows)}")
        results[stage] = _summary(reference, local, stage)
    if export is not None:
        # Publish a completed record only after every input row passed validation.
        with Path(export).open("x", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=HEADER, lineterminator="\n")
            writer.writeheader()
            writer.writerows(measured)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true", help="Compare all 2,656 local steps")
    mode.add_argument("--reference-only", action="store_true", help="Verify the published training CSV")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Report numerical drift without failing the command. Structural errors still fail.",
    )
    parser.add_argument(
        "--export", type=Path, help="Write a new 2,656-row replay CSV from the full local logs"
    )
    args = parser.parse_args()
    if args.export is not None and not args.full:
        parser.error("--export requires --full")
    if args.report_only and args.reference_only:
        parser.error("--report-only requires local logs")
    try:
        result = report() if args.reference_only else compare(export=args.export)
        print(json.dumps(result, indent=2, allow_nan=False))
        if (
            not args.reference_only
            and not args.report_only
            and not all(v["passed"] for v in result.values())
        ):
            raise SystemExit(1)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
