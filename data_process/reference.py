"""Reconstruct the released dialogue bytes and batches from fixed curriculum decisions."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from dataset.frozen import BATCHES, validate_plan

from .language import reference_bytes
from .plan import rate
from .prepare import compact, digest
from .provenance import ADMITTED, ROOT, pinned, recovery_summary, selection

VISUAL = [
    dict(inverse=768, forward=384, policy=640, feedback=256),
    dict(inverse=256, forward=128, policy=1408, feedback=256),
]
# Primary, review, Long, TurboRUA and SPAR answer totals in each phase.
SFT = [
    (16384, 0, 4096, 8580, 7804),
    (22324, 2252, 9830, 12870, 11706),
    (12337, 12239, 13517, 12869, 11707),
]


def rebuild(stage, rows, layout, source):
    """Read position assignments, recompute schedule, token budgets and phase quotas."""
    if hashlib.sha256(compact(layout).encode()).hexdigest() != BATCHES[stage]:
        raise ValueError(f"Changed {stage} assignment")
    if sorted(i for step in layout for b in step for i in b) != list(range(len(rows))):
        raise ValueError(f"Unexpected {stage} document positions")
    steps = []
    phases = defaultdict(Counter)
    for i, step in enumerate(layout, 1):
        phase = 1 + (i > 32) if stage == "visual" else 1 + (i > 256) + (i > 640)
        items = [rows[pos] for b in step for pos in b]
        counts = Counter()
        for item in items:
            for field in ("kind",) if stage == "visual" else ("kind", "src", "suite"):
                counts[item[field]] += item["n"]
        phases[phase].update(counts)
        lr = rate(stage, i, len(layout))
        steps.append(
            dict(
                step=i,
                stage=phase,
                lr=lr,
                merger_lr=lr / 2,
                answers=sum(r["n"] for r in items),
                tokens=sum(r["tokens"] for r in items),
                labels=sum(r["labels"] for r in items),
                image_slots=sum(r["images"] for r in items),
                microbatches=[[rows[pos]["id"] for pos in b] for b in step],
                counts=dict(counts),
            )
        )
    plan = dict(source=source, steps=steps)
    validate_plan(stage, plan, {r["id"]: r for r in rows}, source)
    if stage == "visual":
        if list(phases.values()) != VISUAL:
            raise ValueError("Visual curriculum changed")
    elif [
        tuple(c[k] for k in ("main", "bonus", "Long", "TurboRUA", "SPAR")) for c in phases.values()
    ] != SFT:
        raise ValueError("Robot curriculum changed")
    return plan, dict(phases)


def audit(root, output=None):
    root = Path(root)
    dialogues = reference_bytes()
    if dialogues != pinned(root, "language/language.jsonl").read_bytes():
        raise ValueError("Generated language file differs")
    rows, order = selection(root)
    with pinned(root, "sft/recoveries.csv").open(newline="", encoding="utf-8") as stream:
        recovery = recovery_summary(csv.DictReader(stream, strict=True), order)
    if recovery != dict(events=137, misses=69, drops=68, trajectories=136, corrections=676):
        raise ValueError("The recorded recovery intervals or their supervision changed")
    report = dict(
        recovery=recovery,
        origins=Counter(r["origin"] for r in rows if r["result"] in ADMITTED),
        language=dict(dialogues=224, answers=2048, sha256=hashlib.sha256(dialogues).hexdigest()),
        ledger=Counter(r["result"] for r in rows),
        primary=Counter(r["source"] for r in order if r["kind"] == "main"),
    )
    positions = json.loads((ROOT / "records/layout.json").read_bytes())
    with pinned(root, "plans/lengths.jsonl").open(encoding="utf-8") as f:
        meta = list(map(json.loads, f))
    exports = {"language.jsonl": dialogues}
    for stage in ("visual", "sft"):
        items = [r for r in meta if r["part"] == stage]
        plan, phases = rebuild(stage, items, positions[stage], digest(root / stage / (stage + ".jsonl")))
        name = stage + "_batches.json"
        original = json.loads(pinned(root, "plans/" + name).read_bytes())
        # libm cosine differs at the last bit between systems. Keep the released
        # float spelling after checking the independently computed schedule.
        for calculated, saved in zip(plan["steps"], original["steps"], strict=True):
            for field in ("lr", "merger_lr"):
                if not math.isclose(calculated[field], saved[field], rel_tol=1e-14):
                    raise ValueError(f"Unexpected {stage} {field} at {saved['step']}")
                calculated[field] = saved[field]
            if calculated["counts"] == saved["counts"]:
                calculated["counts"] = {k: calculated["counts"][k] for k in saved["counts"]}
        if plan != original:
            raise ValueError(f"{stage} plan differs from released assignments or schedule")
        exports[name] = compact(plan).encode()
        report[stage] = dict(
            documents=len(items),
            updates=len(plan["steps"]),
            answers=sum(s["answers"] for s in plan["steps"]),
            phases=phases,
        )
    steps = plan["steps"]
    first_half = sum(s["counts"].get("Long", 0) for s in steps[:512])
    long_count = 2 * sum(s["counts"].get("Long", 0) for s in steps) + first_half
    if (first_half, long_count) != (10608, 65494):
        raise ValueError("Unexpected Long coverage in the final half epoch")
    report["sft"].update(last_half_long=first_half, full_run_long=long_count)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        exports["admitted.jsonl"] = "".join(
            compact(r) + "\n" for r in rows if r["result"] in ADMITTED
        ).encode()
        for name, blob in exports.items():
            (output / name).write_bytes(blob)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="New directory for regenerated examples, admitted IDs and batch plans",
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.output), indent=2))


if __name__ == "__main__":
    main()
