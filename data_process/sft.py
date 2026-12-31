"""Select action-only robot supervision from successful, validated replays."""

import math
from collections import defaultdict
from dataclasses import dataclass

from .selection import (
    arguments,
    canonical,
    control,
    digest,
    document,
    eligible,
    excluded,
    load,
    save,
)


@dataclass(frozen=True)
class Recovery:
    """Zero-based source indices. The lift turn includes its measured outcome."""

    close: int
    reopen: int
    retry: int
    lift: int
    target: str
    kind: str


def recoveries(turns):
    """Detect failed close -> reopen -> same-object retry -> measured lift."""

    def next_grip(start, sign):
        return next(
            (i for i in range(start, len(turns)) if turns[i]["action"][6] * sign > 0),
            len(turns),
        )

    used = set()
    for close, t in enumerate(turns):
        if t["action"][6] >= 0:
            continue
        reopen = next_grip(close + 1, 1)
        retry = next_grip(reopen + 1, -1)
        if retry == len(turns) or retry - close > 12 or reopen in used:
            continue
        if turns[reopen]["after"][6] - turns[reopen]["state"][6] < 1:
            continue
        if math.dist(t["state"][:2], turns[retry]["state"][:2]) > 7:
            continue
        # Stop at the next release. A retry must secure one identifiable object.
        stop = next_grip(retry + 1, 1)
        acquired = [
            name
            for name, obj in turns[retry].get("objects_after", {}).items()
            if obj["held"]
        ]
        if len(acquired) != 1:
            continue
        name = acquired[0]
        prior = t.get("objects", {})
        if name not in prior:
            continue
        if (
            min(prior, key=lambda k: math.dist(t["state"][:2], prior[k]["xyz"][:2]))
            != name
        ):
            continue
        if math.dist(t["state"][:2], prior[name]["xyz"][:2]) > 5:
            continue
        records = turns[close : retry + 1]
        if any(
            name not in r.get(k, {})
            for r in records
            for k in ("objects", "objects_after")
        ):
            continue
        if any(
            obj["held"]
            for r in (t, turns[reopen], turns[retry])
            for obj in r["objects"].values()
        ):
            continue
        if any(obj["held"] for obj in turns[reopen]["objects_after"].values()):
            continue
        if any(
            obj["held"]
            for r in records
            for key, obj in r["objects_after"].items()
            if key != name
        ):
            continue
        if (
            max(r["objects_after"][name]["xyz"][2] for r in turns[close:reopen])
            >= prior[name]["xyz"][2] + 2
        ):
            continue
        if any(
            r.get("progress", 0) > t.get("progress", 0) for r in turns[close:reopen]
        ):
            continue
        height = turns[retry]["objects"][name]["xyz"][2]
        for lift in range(retry, stop):
            obj = turns[lift].get("objects_after", {}).get(name)
            if not obj or not obj["held"]:
                break
            if obj["xyz"][2] - height >= 2:
                kind = (
                    "drop"
                    if any(
                        r["objects_after"][name]["held"] for r in turns[close:reopen]
                    )
                    else "miss"
                )
                used.add(reopen)
                yield Recovery(close, reopen, retry, lift, name, kind)
                break


def windows(turns, tokens=None):
    """Overlap context, never loss. Without a token count use a conservative 40-turn split."""
    limit = max(turns) + 1
    if limit <= 40 or (tokens is not None and tokens <= 32768):
        yield 0, limit, turns
        return
    for lo in range(0, limit, 40):
        hi = min(lo + 40, limit)
        kept = [j for j in turns if lo <= j < hi]
        if kept:
            yield max(0, hi - 44), hi, kept


def targets(replays, seed):
    """Deduplicate decision prefixes across layouts while retaining distinct strategies."""
    candidates = defaultdict(list)
    fixes = defaultdict(set)
    for r in replays:
        sid = r["id"]
        bad = set()
        for event in recoveries(r["turns"]):
            bad.update(range(event.close, event.reopen))
            fixes[sid].update(range(event.reopen, event.lift + 1))
        history = digest(r["task"])
        for j, t in enumerate(r["turns"]):
            history = digest(history, t["images"], canonical(t["state"]))
            if j not in bad and t.get("supervised", True):
                candidates[history].append((sid, j))
            history = digest(history, canonical(t["action"]))
    main = defaultdict(set)
    unique = defaultdict(set)
    for key, options in candidates.items():
        sid, j = min(
            options, key=lambda q: (q[1] not in fixes[q[0]], digest(seed, key, q))
        )
        main[sid].add(j)
        if len(options) == 1:
            unique[sid].add(j)
    return main, unique, fixes


def is_long(r):
    return r["suite"].lower() in ("long", "libero_10")


def reviews(replays, main, unique, fixes, seed, review_fraction, answers):
    """Prioritize corrections, then Long episodes and strong joint-motion neighborhoods."""
    primary = sum(map(len, main.values()))
    if not 0 <= review_fraction <= 0.5:
        raise ValueError("review_fraction must be between 0 and 0.5")
    budget = (
        round(primary * review_fraction / (1 - review_fraction))
        if answers is None
        else answers - primary
    )
    if budget < 0:
        raise ValueError(
            f"{primary} main targets exceed the requested budget. Select a smaller input pool."
        )
    groups = defaultdict(list)
    required = []
    for row in replays:
        sid = row["id"]
        available = unique[sid]
        repair = fixes[sid] & available
        required.extend((sid, j) for j in sorted(repair))
        strong = {
            j
            for j, t in enumerate(row["turns"])
            if any(t["action"][:3]) and max(map(abs, t["action"][3:6])) >= 0.1
        }
        near = {j + k for j in strong for k in (-1, 0, 1)}
        extra = (available if is_long(row) else available & near) - repair
        if not extra:
            continue
        progress = any(0 < t.get("progress", 0) < 1 for t in row["turns"])
        rank = (
            not bool(repair),
            not is_long(row),
            not progress,
            -min(5, len(extra & strong)),
            digest(seed, sid),
        )
        groups[row["group"]].append((rank, sid, extra))
    result = defaultdict(set)
    if answers is None and review_fraction == 0:
        return result
    if len(required) > budget:
        if answers is not None:
            raise ValueError("Requested budget cannot cover all verified recoveries")
        budget = len(required)
    for sid, j in required:
        result[sid].add(j)
    left = budget - len(required)
    # Prefer distinct layouts before selecting their runner-up.
    ranked = [
        (rank, priority, sid, extra)
        for values in groups.values()
        for rank, (priority, sid, extra) in enumerate(sorted(values)[:2])
    ]
    for _, _, sid, extra in sorted(ranked):
        if not left:
            break
        take = sorted(extra, key=lambda j: digest(seed, sid, j))[:left]
        result[sid].update(take)
        left -= len(take)
    if left and answers is not None:
        raise ValueError(f"Missing {left} eligible unique review targets")
    return result


def assign_phases(rows, main, bonus, seed):
    """Allocate whole units per source and suite, keeping room for later reviews."""
    strata = defaultdict(list)
    for row in rows:
        if main[row["id"]]:
            strata[row["src"], is_long(row)].append(row)
    for (_, long_task), pool in sorted(strata.items()):
        # Three phase lengths 1/4, 3/8, 3/8 with target Long fractions .25, .40, .55.
        weights = [
            w * (share if long_task else 1 - share)
            for w, share in zip((0.25, 0.375, 0.375), (0.25, 0.4, 0.55))
        ]
        size = sum(len(main[r["id"]]) + len(bonus.get(r["id"], ())) for r in pool)
        room = [size * w / sum(weights) for w in weights]
        units = []
        for row in sorted(
            pool, key=lambda r: (not bool(bonus.get(r["id"])), digest(seed, r["id"]))
        ):
            sid = row["id"]
            opts = range(2) if bonus.get(sid) else range(3)
            phase = max(opts, key=lambda i: room[i] / weights[i])
            units.append((row, phase, "main", main[sid]))
            room[phase] -= len(main[sid])
            if bonus.get(sid):
                later = max(range(phase + 1, 3), key=lambda i: room[i] / weights[i])
                units.append((row, later, "bonus", bonus[sid]))
                room[later] -= len(bonus[sid])
        yield from units


def select(
    rows,
    seed=42,
    min_distance=0.5,
    exclude_images=(),
    review_fraction=0.22,
    answers=None,
):
    pool = eligible(rows, min_distance, exclude_images)
    main, unique, fixes = targets(pool, seed)
    bonus = reviews(pool, main, unique, fixes, seed, review_fraction, answers)
    units = assign_phases(pool, main, bonus, seed)
    for r, phase, kind, chosen in sorted(
        units, key=lambda u: (u[1], digest(seed, u[0]["group"], u[0]["id"], u[2]))
    ):
        ix = digest(r["id"], kind)
        for start, _, indices in windows(sorted(chosen), r.get("tokens")):
            yield document(
                r,
                "sft",
                phase + 1,
                kind,
                control(r, indices, start),
                [2 * (j - start + 1) for j in indices],
                offset=start,
                ix=ix,
                turns=indices,
                corrections=sorted(fixes[r["id"]] & set(indices)),
            )


def main():
    parser = arguments(__doc__)
    parser.add_argument("--review-fraction", type=float, default=0.22)
    parser.add_argument(
        "--answers",
        type=int,
        help="Require exactly this many targets, including all primary decisions",
    )
    args = parser.parse_args()
    save(
        args.output,
        select(
            load(args.input),
            args.seed,
            args.min_distance,
            excluded(args.exclude_images),
            args.review_fraction,
            args.answers,
        ),
    )


if __name__ == "__main__":
    main()
