"""Select inverse, forward, feedback and policy targets from measured visual replays."""

import itertools
import json
import math
from collections import Counter, defaultdict

from .language_prompts import packed
from .selection import (
    AXES,
    arguments,
    canonical,
    control,
    digest,
    document,
    eligible,
    excluded,
    load,
    save,
    text,
    views,
)

INVERSE = {
    "x-": 64,
    "x+": 160,
    "y-": 168,
    "y+": 168,
    "z-": 168,
    "z+": 168,
    "open": 64,
    "close": 64,
}
FORWARD = {"gap": 96, "lift": 80, "x": 40, "y": 40}
SKILLS = ("approach", "grasp", "transfer", "multi")
TARGETS = (
    {"inverse": 768, "forward": 384, "policy": 640, "feedback": 256},
    {"inverse": 256, "forward": 128, "policy": 1408, "feedback": 256},
)


def delta(t):
    return [round(b - a, 1) + 0.0 for a, b in zip(t["state"], t["after"])]


def category(d):
    if max(map(abs, d[:3])) < 0.5:
        return "open" if d[6] >= 1 else "close" if d[6] <= -1 else None
    i = max(range(3), key=lambda a: abs(d[a]))
    if abs(d[i]) < 1 or sum(abs(abs(v) - abs(d[i])) < 0.2 for v in d[:3]) > 1:
        return None
    return "xyz"[i] + ("+" if d[i] > 0 else "-")


def question(system, parts, answer):
    return [
        dict(role="system", content=system),
        dict(role="user", content=parts),
        dict(role="assistant", content=answer),
    ]


def round_robin(buckets):
    for values in itertools.zip_longest(*buckets):
        yield from (x for x in values if x is not None)


def inverse(pool, seed):
    by_category = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in pool:
        for j, (t, u) in enumerate(zip(row["turns"], row["turns"][1:])):
            if t.get("intervention_actions"):
                continue
            key = tuple(t["images"] + u["images"])
            d = delta(t)
            cat = category(d)
            if not cat or key in seen or t["images"] == u["images"]:
                continue
            seen.add(key)
            by_category[cat][row["group"]].append((row, j, d))
    for cat, quota in INVERSE.items():
        bins = defaultdict(list)
        for group, bucket in sorted(by_category[cat].items()):
            ordered = sorted(bucket, key=lambda a: digest(seed, a[0]["id"], a[1]))
            for rank, (row, j, d) in enumerate(ordered):
                amplitude = max(map(abs, d[:3] + d[6:]))
                bins[sum(amplitude >= x for x in (3, 8, 16))].append(
                    (rank, digest(seed, group, j), row, j, d)
                )
        chosen = list(
            itertools.islice(
                round_robin(
                    [sorted(v, key=lambda a: a[:2]) for _, v in sorted(bins.items())]
                ),
                quota,
            )
        )
        chosen.sort(key=lambda a: digest(seed, "phase", a[1]))
        for i, (_, __, row, j, d) in enumerate(chosen):
            t, u = row["turns"][j : j + 2]
            q = "Estimate the actual change from the first observation to the second. Use the gripper center for x, y and z. Use the change in finger separation for width. Return one JSON object with x, y, z and width, rounded to one decimal place."
            a = json.dumps(dict(zip(["x", "y", "z", "width"], d[:3] + d[6:])))
            msg = question(
                AXES,
                [
                    text(q + "\nFirst observation:\n"),
                    *views(t),
                    text("\nSecond observation:\n"),
                    *views(u),
                ],
                a,
            )
            yield document(
                row,
                "visual",
                1 if i < quota * 3 // 4 else 2,
                "inverse",
                msg,
                [2],
                family=row["group"],
                subtype=cat,
            )


def outcome(t, kind):
    """Resolve thresholded labels only for a visible single target with an observed outcome."""
    if t.get("timeout") or t.get("visible_pixels", 0) < 64:
        return None
    objects = t.get("objects", {})
    if len(objects) != 1:
        return None
    name, x = next(iter(objects.items()))
    y = t.get("objects_after", {}).get(name)
    if not y:
        return None
    before, z = t["state"], t["after"]
    if kind == "gap":
        if before[6] < 6 or x["held"]:
            return None
        return 1 if z[6] > 3 else 0 if z[6] < 2 else None
    if kind == "lift":
        dz = y["xyz"][2] - x["xyz"][2]
        if y["held"] and dz >= 3:
            return 1
        if not y["held"] and not x["held"] and abs(dz) < 1:
            return 0
        return None
    if kind in ("x", "y"):
        i = "xy".index(kind)
        offset = y["xyz"][i] - z[i]
        if (
            not x["held"]
            and not y["held"]
            and abs(offset) >= 1
            and abs(before[i] - z[i]) >= 1
        ):
            return int(offset > 0)
    return None


def prediction(row, t, kind, label):
    system = (
        AXES
        + " An action gives changes in position, orientation (radians) and finger separation. Predict what will happen when the controller finishes this one action."
    )
    q = (
        ("Task: " + row["task"] + "\n" if kind != "gap" else "")
        + "Action: "
        + json.dumps(packed(canonical(t["action"])))
        + "\n"
    )
    if kind == "gap":
        q += 'Will the final finger separation be below 2 cm or above 3 cm? Answer only "below" or "above".'
        answers = ["below", "above"]
    elif kind == "lift":
        q += 'Will the target rise by at least 3 cm from its current position and still be held at the end? Answer only "yes" or "no".'
        answers = ["no", "yes"]
    else:
        q += f'At the end, will the target center be on the positive or negative {kind} side of the gripper center? Answer only "positive" or "negative".'
        answers = ["negative", "positive"]
    return question(system, [text(q + "\n"), *views(t)], answers[label])


def forward(pool, seed):
    pairs = defaultdict(lambda: [[], []])
    for row in pool:
        for t in row["turns"]:
            if t.get("intervention_actions") or not t.get("supervised", True):
                continue
            for kind in t.get("probes", []):
                if kind not in FORWARD:
                    raise ValueError(f"Unrecognized probe {kind}")
                label = outcome(t, kind)
                if label is not None:
                    pairs[kind, row["task"], tuple(canonical(t["action"]))][
                        label
                    ].append((row, t))
    used = defaultdict(set)
    counts = Counter()
    for (kind, task, command), (neg, pos) in sorted(
        pairs.items(), key=lambda item: digest(seed, item[0])
    ):
        if not neg or not pos:
            continue
        for a, x in sorted(neg, key=lambda item: digest(seed, item[1]["images"])):
            if counts[kind] >= FORWARD[kind]:
                break
            if tuple(x["images"]) in used[kind]:
                continue

            def matches():
                for b, y in pos:
                    if x["images"] == y["images"] or tuple(y["images"]) in used[kind]:
                        continue
                    dw = abs(round(x["state"][6] - y["state"][6], 1))
                    dz = abs(x["state"][2] - y["state"][2])
                    if kind in ("lift", "gap") and (
                        dz > 1.5 or dw > (0 if kind == "lift" else 0.2)
                    ):
                        continue
                    yield (
                        (x["state"] != y["state"], dw, dz, digest(seed, y["images"])),
                        b,
                        y,
                    )

            match = min(matches(), default=None, key=lambda t: t[0])
            if match is None:
                continue
            _, b, y = match
            contrast = digest(kind, task, command, x["images"], y["images"])
            phase = 1 if counts[kind] < FORWARD[kind] * 3 // 4 else 2
            counts[kind] += 1
            for label, (row, t) in enumerate(((a, x), (b, y))):
                used[kind].add(tuple(t["images"]))
                yield document(
                    row,
                    "visual",
                    phase,
                    "forward",
                    prediction(row, t, kind, label),
                    [2],
                    family=row["group"],
                    subtype=kind,
                    contrast=contrast,
                )


def evidence(t, reference):
    before, after = t["state"], t["after"]
    for name, obj in t.get("objects", {}).items():
        final = t.get("objects_after", {}).get(name)
        if not final:
            continue
        if not obj["held"] and final["held"]:
            return "contact"
        if obj["held"] and final["held"] and final["xyz"][2] - obj["xyz"][2] >= 2:
            return "lift"
    if before[6] < 3 and after[6] - before[6] >= 1:
        return "reopen"
    if after[6] < before[6] - 1:
        return None
    if (
        math.dist(before[:3], reference[:3]) - math.dist(after[:3], reference[:3])
        > 0.15
    ):
        return "closer_to_reference"
    return None


def feedback(pool, seed):
    rows = {r["id"]: r for r in pool}
    occupied = set()
    phase = 1
    count = 0
    for branch in sorted(pool, key=lambda r: digest(seed, r["id"])):
        if not branch.get("reference_id"):
            continue
        ref = rows.get(branch["reference_id"])
        j = branch.get("fork_turn")
        if ref is None:
            continue
        if (
            ref["group"] != branch["group"]
            or ref["task"] != branch["task"]
            or ref is branch
        ):
            raise ValueError("Mismatched reference and branch")
        a, b = ref["turns"], branch["turns"]
        if not isinstance(j, int) or not 1 <= j < min(len(a), len(b)):
            raise ValueError(
                "fork_turn must index the first response to the intervention"
            )
        if (ref["id"], j) in occupied or j >= 40:
            continue
        if any(
            a[k][f] != b[k][f] for k in range(j) for f in ("images", "state", "action")
        ):
            continue
        if a[j]["images"] == b[j]["images"] or not all(
            t.get("supervised", True) for t in (a[j], b[j])
        ):
            continue
        x, y = a[j]["action"], b[j]["action"]

        def sign(v):
            return (v > 0) - (v < 0)

        if (
            sign(x[6]) == sign(y[6])
            and sign(x[2]) == sign(y[2])
            and math.dist(x[:3], y[:3]) < 2
        ):
            continue
        candidates = [
            (k, evidence(b[k], a[j]["after"]))
            for k in range(j, min(j + 8, len(b), 40))
            if b[k].get("supervised", True)
        ]
        if not candidates[0][1]:
            continue
        if count == 256:
            phase += 1
            count = 0
        if phase > 2:
            break
        follow = sorted(
            [(k, v) for k, v in candidates[1:] if v],
            key=lambda kv: (kv[1] not in ("lift", "contact"), kv[0]),
        )
        # Never reserve a single answer at a phase boundary. Pairs need at least two slots.
        extra = min(len(follow), 4, 254 - count)
        if count + 2 + extra == 255:
            if extra:
                extra -= 1
            else:
                continue
        chosen = sorted([candidates[0], *follow[:extra]])
        pair = digest("feedback", ref["id"], branch["id"], j)
        for r, indices, role in [
            (ref, [j], "reference"),
            (branch, [k for k, _ in chosen], "correction"),
        ]:
            occupied.update((r["id"], k) for k in indices)
            count += len(indices)
            yield document(
                r,
                "visual",
                phase,
                "feedback",
                control(r, indices),
                [2 * k + 2 for k in indices],
                pair,
                family=r["group"],
                role=role,
                turns=indices,
                evidence=[] if role == "reference" else [v for _, v in chosen],
            )


def skill(t):
    if "skill" in t:
        if t["skill"] not in SKILLS:
            raise ValueError("Unknown skill: " + str(t["skill"]))
        return t["skill"]
    if 0 < t.get("progress", 0) < 1:
        return "multi"
    if t["action"][6] < 0:
        return "grasp"
    if t["action"][6] > 0 or any(o["held"] for o in t.get("objects", {}).values()):
        return "transfer"
    return "approach"


def policy(pool, seed, used):
    buckets = defaultdict(list)
    for row in pool:
        if row.get("reference_id"):
            continue
        for i, t in enumerate(row["turns"][:40]):
            if (row["id"], i) in used or not t.get("supervised", True):
                continue
            priority = (
                not bool(t["action"][6]),
                t.get("progress", 0) < 0.5,
                digest(seed, row["id"], i),
            )
            buckets[skill(t)].append((priority, row, i))
    chosen = defaultdict(list)
    phases = {}
    for phase, quotas in enumerate(((160, 160, 160, 160), (288, 288, 288, 544)), 1):
        for label, quota in zip(SKILLS, quotas):
            count = 0
            # Prefer complete eligible episodes so other phase-two skills retain data.
            priority = sorted(
                buckets[label], key=lambda item: (digest(seed, item[1]["id"]), item[0])
            )
            priority.sort(key=lambda item: item[1]["id"] not in phases)
            for _, row, i in priority:
                if count >= quota:
                    break
                sid = row["id"]
                if phases.setdefault(sid, phase) != phase:
                    continue
                chosen[sid].append(i)
                count += 1
    for row in pool:
        sid = row["id"]
        if sid not in chosen:
            continue
        indices = sorted(chosen[sid])
        yield document(
            row,
            "visual",
            phases[sid],
            "policy",
            control(row, indices),
            [2 * j + 2 for j in indices],
            family=row["group"],
            turns=indices,
            skills=[skill(row["turns"][i]) for i in indices],
        )


def select(rows, seed=42, min_distance=0.5, exclude_images=(), strict=False):
    pool = eligible(rows, min_distance, exclude_images)
    corrections = list(feedback(pool, seed))
    used = {(r["sid"], j) for r in corrections for j in r["turns"]}
    docs = [
        *inverse(pool, seed),
        *forward(pool, seed),
        *corrections,
        *policy(pool, seed, used),
    ]
    if strict:
        for phase, quota in enumerate(TARGETS, 1):
            actual = Counter()
            for row in docs:
                if row["phase"] == phase:
                    actual[row["kind"]] += row["n"]
            if dict(actual) != quota:
                raise ValueError(
                    f"Insufficient phase {phase} coverage. Wanted {quota}, got {dict(actual)}"
                )
    yield from sorted(
        docs, key=lambda r: (r["phase"], digest(seed, r["unit_id"]), r["id"])
    )


def main():
    parser = arguments(__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require the full two-phase 4,096-answer budget",
    )
    args = parser.parse_args()
    save(
        args.output,
        select(
            load(args.input),
            args.seed,
            args.min_distance,
            excluded(args.exclude_images),
            args.strict,
        ),
    )


if __name__ == "__main__":
    main()
