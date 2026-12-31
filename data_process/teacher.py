"""Inspect the retained PEAR source actions or reconstruct their LIBERO resets.

The released training documents and masks are authoritative for training.
This optional adapter lets a researcher audit where their targets came from.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import replay
from .language_prompts import packed
from .selection import vector

RECORD = Path(__file__).resolve().parents[1] / "dataset/records/teacher.json"
SHA256 = "e849a0fac8479b1342f214a652032f8fd36798c0a6a839ffa8263033af2d83be"


def read_sources():
    raw = RECORD.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected PEAR action record")
    rows = json.loads(raw)
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or len(rows) != 726:
        raise ValueError("Missing or duplicated rollout")
    for row in rows:
        if (
            len(row["actions"]) != len(row["supervised"])
            or not all(type(x) is bool for x in row["supervised"])
            or not all(vector(a) for a in row["actions"])
        ):
            raise ValueError("Invalid action or source mask")
        if (
            len(row["observed_states"]) != 1 + len(row["actions"])
            or not all(map(vector, row["observed_states"]))
            or len(row["native_steps"]) != len(row["actions"])
            or (row["selected"] and row["excluded_by"])
        ):
            raise ValueError("Invalid transition sequence or selection flag")
        if row["mode"] == "normal":
            replay.positions(row["init"])
            continue
        parent = by_id[row["reference_id"]]
        k = row["fork_turn"]
        if (
            parent["mode"] != "normal"
            or row["supervised"][k - 1]
            or not 1 <= k < min(len(row["actions"]), len(parent["actions"]))
            or row["actions"][:k] != parent["actions"][:k]
            or not row["executed_at_fork"]
            or not all(map(vector, row["executed_at_fork"]))
            or any(
                row[f] != parent[f]
                for f in ("suite", "task_id", "reset_seed", "initial_rgb_pair_sha256")
            )
        ):
            raise ValueError(f"Invalid intervention branch {row['id']}")
    return by_id


def forward_answer(p):
    """Apply the collection thresholds to the measured counterfactual, not the teacher's action."""
    a, b = p["pre"], p["post"]
    if p["outcome"] == "timeout" or not 1 <= p["native"] < p["budget"] or max(p["visible"]) < 64:
        raise ValueError("Invalid physical probe")
    if p["kind"] == "gap":
        width = p["after"][6]
        if p["before"][6] >= 6 and not a["held"] and (width > 3 or width < 2):
            return "above" if width > 3 else "below"
    elif p["kind"] == "lift":
        dz = b["xyz"][2] - a["xyz"][2]
        if b["held"] and dz >= 3:
            return "yes"
        if not b["held"] and not a["held"] and abs(dz) < 1:
            return "no"
    elif p["kind"] in ("x", "y"):
        i = "xy".index(p["kind"])
        d = b["xyz"][i] - p["after"][i]
        if not a["held"] and not b["held"] and abs(d) >= 1 and abs(p["before"][i] - p["after"][i]) >= 1:
            return "positive" if d > 0 else "negative"
    raise ValueError("Ambiguous physical probe")


def verify_targets(rows, dataset):
    """Join all released visual targets and verify explicit EEF answers numerically."""
    folder = Path(dataset) / "visual"
    index = json.loads((folder / "train_index.json").read_bytes())
    seen, used = set(), set()
    totals = Counter()
    with (folder / "visual.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            doc = json.loads(line)
            key = doc["id"]
            if key in seen:
                raise ValueError(f"Duplicate visual document {key}")
            seen.add(key)
            targets = index[key]["targets"]
            for target, position in zip(targets, doc["loss_message_indices"], strict=True):
                sid, turn, kind = target["episode"], target["turn"], target["kind"]
                r = rows[sid]
                used.add(sid)
                if (
                    target["family"] != r.get("reference_id", sid)
                    or target["suite"] != r["suite"]
                    or not 1 <= turn <= len(r["actions"])
                ):
                    raise ValueError(f"Wrong source at {key}/{turn}")
                msg = doc["messages"][position]
                if msg["role"] != "assistant":
                    raise ValueError(f"Invalid target role in {key}")
                if kind in {"policy", "feedback"}:
                    text = msg["content"].strip()
                    if not text.startswith("```json") or not text.endswith("```"):
                        raise ValueError(f"Unexpected EEF format at {key}/{turn}")
                    if not r["supervised"][turn - 1] or json.loads(text[7:-3]) != packed(
                        r["actions"][turn - 1]
                    ):
                        raise ValueError(f"Source command differs at {key}/{turn}")
                elif kind == "inverse":
                    a, b = r["observed_states"][turn - 1 : turn + 1]
                    actual = dict(
                        zip(("x", "y", "z", "width"), [round(b[i] - a[i], 1) for i in (0, 1, 2, 6)])
                    )
                    if json.loads(msg["content"]) != actual:
                        raise ValueError(f"Inverse dynamics mismatch at {key}/{turn}")
                elif kind == "forward":
                    probe = r["probes_by_document"][key]
                    if (
                        probe["turn"] != turn
                        or probe["kind"] != target["subtype"]
                        or forward_answer(probe) != msg["content"].strip()
                    ):
                        raise ValueError(f"Forward dynamics mismatch at {key}/{turn}")
                totals[kind] += 1
    if used != {k for k, r in rows.items() if r["selected"]}:
        raise ValueError("Selected episodes do not match the public index")
    if seen != set(index) or totals != dict(policy=2048, feedback=512, forward=512, inverse=1024):
        raise ValueError("Incomplete visual course")
    return dict(
        documents=len(seen),
        sources_used=len(used),
        targets=totals,
        verified_targets=sum(totals.values()),
        numeric_action_matches=totals["policy"] + totals["feedback"],
    )


def materialize(rows, output):
    """Rebuild one state per family and publish only a complete validated input."""
    if output.exists():
        raise FileExistsError(output)
    # Held-out families are retained for provenance but never exported to the selector.
    states = {sid: row["init"] for sid, row in rows.items() if row["mode"] == "normal"}
    examples = replay.validate(
        dict(r, init=states[r.get("reference_id", sid)])
        for sid, r in rows.items()
        if not r["excluded_by"]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in examples)
    with output.open("x", encoding="utf8") as f:
        f.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, help="Join the published visual documents (metadata only)"
    )
    parser.add_argument(
        "--output", type=Path, help="Export eligible replay inputs with their original simulator states"
    )
    args = parser.parse_args()
    rows = read_sources()
    stats = dict(
        episodes=len(rows),
        eligible=sum(not r["excluded_by"] for r in rows.values()),
        decisions=sum(len(r["actions"]) for r in rows.values()),
        modes=Counter(r["mode"] for r in rows.values()),
    )
    if args.dataset:
        stats.update(verify_targets(rows, args.dataset))
    if args.output:
        materialize(rows, args.output)
        stats["output"] = str(args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
