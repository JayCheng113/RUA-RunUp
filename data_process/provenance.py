"""Resolve public benchmark IDs and audit the historical admission decisions."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "dataset"
SOURCES_SHA = "349bb7090ee0378eb463cbf1633393eda77cfb61aa88280c6edcb836b0b72955"
ADMITTED = {"selected", "alternate_same_scene"}
DISPOSITIONS = dict(
    selected=1719,
    alternate_same_scene=1858,
    held_out=311,
    pending_instruction_review=73,
    original_duplicate=7,
    task_failed=898,
    repeat_failed=1,
)


def pinned(root, name):
    p = Path(root) / name
    expected = json.loads((ROOT / "training_manifest.json").read_bytes())[name]
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Expected the published {name}")
    return p


def sources():
    path = ROOT / "records/sources.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES_SHA:
        raise ValueError("Unexpected source ID mapping")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, strict=True))
    by_id = {r["id"]: r for r in rows}
    if not len(rows) == len(by_id) == len({r["source_id"] for r in rows}) == 4867:
        raise ValueError("Source crosswalk is incomplete or ambiguous")
    return by_id


def action_fingerprint(actions, supervised):
    if len(actions) != len(supervised) or not all(type(x) is bool for x in supervised):
        raise ValueError("Invalid source mask")
    masked = [i for i, enabled in enumerate(supervised) if not enabled]
    values = [[float(v) for v in a] for a in actions]
    raw = json.dumps([values, masked], separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def decisions(root):
    mapping = sources()
    with pinned(root, "sft/selection.jsonl").open(encoding="utf-8") as f:
        rows = list(map(json.loads, f))
    if {r["id"] for r in rows} != mapping.keys() or Counter(r["result"] for r in rows) != DISPOSITIONS:
        raise ValueError("Selection coverage differs from the published run")
    for row in rows:
        row.update(mapping[row["id"]])
        if row["result"] in ADMITTED and row["group_flags"]:
            raise ValueError(f"Held-out scene in course: {row['id']}")
    return rows


def accepted(rows):
    return {
        ("spar-" if r["origin"] == "SPAR" else "turbo-") + r["source_id"]: r
        for r in rows
        if r["result"] in ADMITTED
    }


def resolve(item, allowed):
    """Map a verified raw demonstration to its release ID, or skip an excluded row."""
    ref = allowed.get(item["id"])
    if ref is None:
        return None
    if (
        f"{item['suite']}-{item['task_id']}" != ref["key"]
        or len(item["actions"]) != ref["source_turns"]
        or action_fingerprint(item["actions"], item["supervised"]) != ref["actions_mask_sha256"]
    ):
        raise ValueError(f"Source task, action or mask changed for {ref['id']}")
    return dict(item, id=ref["id"])


def selection(root):
    rows = decisions(root)
    pool = {r["id"]: r for r in accepted(rows).values()}
    order = json.loads(pinned(root, "sft/order.json").read_bytes())
    seen = {}
    review = set()
    for unit in order:
        sid = unit["sid"]
        r = pool.get(sid)
        turns = unit["turns"]
        if (
            not r
            or any(r[k] != unit[k] for k in ("key", "group", "scene"))
            or unit["source"] != ("SPAR" if r["origin"] == "SPAR" else "TurboRUA")
            or not turns
            or len(turns) != unit["n"]
            or turns != sorted(set(turns))
            or not 0 <= turns[0] <= turns[-1] < r["executed"]
        ):
            raise ValueError(f"Invalid selection or turn mask for {sid}")
        if unit["kind"] == "main" and sid not in seen:
            seen[sid] = unit
        elif (
            unit["kind"] == "bonus"
            and sid in seen
            and sid not in review
            and unit["p"] > seen[sid]["p"]
            and set(turns) <= set(seen[sid]["turns"])
        ):
            review.add(sid)
        else:
            raise ValueError(f"Unexpected review or repeated selection for {sid}")
    if seen.keys() != pool.keys() or len(review) != 895:
        raise ValueError("The original trajectory membership changed")
    return rows, order


def recovery_summary(events, order):
    """Join one-based recorded events to zero-based primary and review supervision."""
    units = {(row["sid"], row["kind"]): row for row in order}
    counts = Counter()
    corrections = set()
    for row in events:
        sid, kind = row["sample_id"], row["event"]
        close, reopen, retry, lift = [
            int(row[name]) - 1
            for name in ("first_close", "reopen", "retry_close", "lift_observed_after")
        ]
        main = units.get((sid, "main"))
        review = units.get((sid, "bonus"))
        height = float(row["lift_cm"])
        if (
            not main
            or not review
            or kind not in ("miss", "drop")
            or row["source"] != main["source"]
            or row["suite"] != main["suite"]
            or not 0 <= close < reopen < retry <= lift
            or retry - close > 12
            or not math.isfinite(height)
            or height < 2
        ):
            raise ValueError(f"Invalid recovery event for {sid}")
        target = set(range(reopen, lift + 1))
        if (
            set(range(close, reopen)).intersection(main["turns"])
            or not target.issubset(main["turns"])
            or not target.issubset(review["turns"])
        ):
            raise ValueError(f"Unexpected recovery mask for {sid}")
        counts[kind] += 1
        corrections.update((sid, i) for i in target)
    return dict(
        events=sum(counts.values()),
        misses=counts["miss"],
        drops=counts["drop"],
        trajectories=len({sid for sid, _ in corrections}),
        corrections=len(corrections),
    )
