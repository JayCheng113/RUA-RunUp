"""Recount a LIBERO CSV or verify a completed run against its episode records."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .cases import SCOPE, select, starts, validate
from .protocol import CONFIG, PANELS, SUITES, key, panel, read, sha
from .runtime import MODE, records


def outcomes(source, expected, selection=None):
    """Read one CSV and require exactly one binary result for each expected key."""
    path = Path(source)
    if path.is_dir():
        raise ValueError("Use analyze() to verify a run directory")
    scores = {}
    by_index = dict(zip(map(str, selection["case_indices"]), expected, strict=True)) if selection else {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        names = reader.fieldnames or []
        required = {"suite", "task_id", "trial_id", "success"}
        if selection:
            required.update(("index", "scope", "selection_sha256"))
        elif "selection_sha256" in names:
            raise ValueError(f"{path}: subset requires --cases")
        if len(set(names)) != len(names) or not required.issubset(names):
            raise ValueError(f"{path}: need unique columns {sorted(required)}")
        for row in reader:
            if not selection and row.get("scope") == SCOPE:
                raise ValueError(f"{path}: subset requires --cases")
            if None in row or any(
                not (row[k] or "").isascii() or not row[k].isdecimal() for k in ("task_id", "trial_id")
            ):
                raise ValueError(f"{path} line {reader.line_num}: invalid case ID or row width")
            case = key(row)
            if case in scores:
                raise ValueError(f"{path}: duplicate case {case}")
            if selection and (
                row["scope"] != selection["scope"]
                or row["selection_sha256"] != selection["selection_sha256"]
                or by_index.get(row["index"]) != case
            ):
                raise ValueError(f"{path}: selection mismatch for {case}")
            if row["success"] not in ("0", "1"):
                raise ValueError(f"{path}: non-binary outcome for {case}")
            scores[case] = int(row["success"])
    missing = set(expected) - scores.keys()
    extra = scores.keys() - set(expected)
    if missing or extra:
        raise ValueError(f"{path}: {len(missing)} missing and {len(extra)} unexpected cases")
    return scores


def verify_run(run, episodes, full, spec):
    """Bind the completion receipt, model identity, panel, CSVs and simulator traces."""
    prefix = "subset-" if spec else ""
    checked = read(run / "checked.json")
    if validate(checked, len(full)) != spec:
        raise ValueError("Run selection mismatch")
    receipt = read(run / (prefix + "complete.json"))
    step = receipt["checkpoint_step"]
    if type(step) is not int or step < 1 or list(checked["models"]) != [str(step)]:
        raise ValueError("Invalid checkpoint step")
    model = checked["models"][str(step)]
    parts = model["parts"]
    if not parts or not all(re.fullmatch("[0-9a-f]{64}", value) for value in parts.values()):
        raise ValueError("Invalid model part digests")
    digest = (
        next(iter(parts.values()))
        if len(parts) == 1
        else hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    )
    if not (
        model["sha"] == receipt["model_sha"] == digest
        and model["step"] == step
        and checked["episodes"] == receipt["panel_sha256"] == sha(episodes)
        and checked["settings"] == CONFIG
        and checked["versions"] == CONFIG["versions"]
        and receipt["checked_sha256"] == sha(run / "checked.json")
        and receipt["state"] == "complete"
        and receipt["mode"] == MODE
        and all(receipt.get(k) == v for k, v in (spec or {}).items())
    ):
        raise ValueError("Run identity or completion mismatch")
    finished = run / str(step) / (prefix + "finished.json")
    files = {
        "finished_sha256": finished,
        "metrics_sha256": run / (prefix + "metrics.csv"),
        "outcomes_sha256": run / (prefix + "outcomes.csv"),
    }
    for name, path in files.items():
        if receipt.get(name) != sha(path):
            raise ValueError(f"Missing or changed export digest for {path.name}")
    envs = [dict(suite=s, task_id=t, trial_id=u) for s, t, u in full]
    rows = records(run, step, checked, envs, spec)
    expected = [full[i] for i in spec["case_indices"]] if spec else full
    scores = outcomes(files["outcomes_sha256"], expected, spec)
    if not (
        rows == read(finished)
        and scores == {key(r): int(r["success"]) for r in rows}
        and scores == outcomes(files["metrics_sha256"], expected, spec)
    ):
        raise ValueError("Outcomes disagree with episode records")
    suites = {}
    for (suite, _, _), success in scores.items():
        tally = suites.setdefault(suite, dict(episodes=0, success=0))
        tally["episodes"] += 1
        tally["success"] += success
    if not (
        receipt["episodes"] == len(scores)
        and receipt["success"] == sum(scores.values())
        and receipt["suites"] == suites
        and receipt["requests"] == sum(r["requests"] for r in rows)
        and receipt["attempts"] == sum(r["attempt_id"] for r in rows)
        and receipt["failures"] == Counter(r["reason"] for r in rows if not r["success"])
        and (not spec or receipt["success_pct"] == 100 * sum(scores.values()) / len(scores))
    ):
        raise ValueError("Outcomes disagree with run summary")
    return scores, dict(checkpoint_step=step, model_sha=digest, attempts=receipt["attempts"])


def summarize(keys, scores):
    n = len(keys)
    if not n:
        raise ValueError("Empty panel")
    wins = sum(scores[k] for k in keys)
    return dict(episodes=n, successes=wins, success_pct=100 * wins / n)


def published_results(path, keys):
    """Recount the model's public episode archive without any training snapshot."""
    expected = read(PANELS / "latency.json")["sha256"]["results.jsonl"]
    if sha(path) != expected:
        raise ValueError("Expected the pinned RunUp-4B results.jsonl")
    labels = {f"{SUITES[s].lower()}-{t:02d}-{i:02d}": (s, t, i) for s, t, i in keys}
    scores = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        k = labels.get(row["sample"])
        if k is None or k in scores or type(row["success"]) is not bool:
            raise ValueError("Unexpected, duplicate or invalid archived result")
        scores[k] = int(row["success"])
    if len(scores) != len(keys):
        raise ValueError("Incomplete archived panel")
    return scores


def analyze(episodes, candidate, task_csv=None, cases=None):
    full = panel(episodes)
    spec = select(cases, full)
    keys = [full[i] for i in spec["case_indices"]] if spec else full
    path = Path(candidate)
    if path.is_dir():
        try:
            scores, info = verify_run(path, episodes, full, spec)
        except (KeyError, AttributeError, TypeError, IndexError, OSError) as exc:
            raise ValueError(f"Incomplete or malformed run directory: {exc}") from exc
        report = dict(source="verified_run", **info)
    elif path.suffix == ".jsonl":
        if spec or len(keys) != 2000:
            raise ValueError("Published results require the complete 2,000-start panel")
        scores = published_results(path, keys)
        report = dict(source="published_archive_recount", archive_sha256=sha(path))
    else:
        scores = outcomes(path, keys, spec)
        report = dict(source="csv_recount", csv_sha256=sha(path))
    report.update(
        panel_sha256=sha(episodes),
        overall=summarize(keys, scores),
        suites={
            label: summarize([k for k in keys if k[0] == name], scores)
            for name, label in SUITES.items()
            if any(k[0] == name for k in keys)
        },
    )
    if spec:
        report.update(**spec, cases=starts(spec, full))
        for row in report["cases"]:
            row["success"] = scores[key(row)]
    if task_csv is not None:
        rows = []
        for suite, task in sorted({k[:2] for k in keys}):
            subset = [k for k in keys if k[:2] == (suite, task)]
            row = dict(suite=suite, task_id=task, **summarize(subset, scores))
            if spec:
                row.update(scope=spec["scope"], selection_sha256=spec["selection_sha256"])
            rows.append(row)
        with Path(task_csv).open("x", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--episodes", type=Path, help="Pinned TurboRUA episode JSON")
    source.add_argument("--panel", choices=("2000", "400"), default="2000")
    parser.add_argument(
        "--candidate",
        required=True,
        type=Path,
        help="Run directory, outcomes.csv or the published results.jsonl",
    )
    parser.add_argument("--cases", help="Full-panel row indices or suite:task:trial keys")
    parser.add_argument("--task-csv", type=Path, help="Write one row per task to a new CSV")
    args = parser.parse_args()
    path = args.episodes or PANELS / ("libero_all.json" if args.panel == "2000" else "subset_400.json")
    try:
        result = analyze(path, args.candidate, task_csv=args.task_csv, cases=args.cases)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
