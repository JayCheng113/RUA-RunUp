"""Build deterministic, phase-aware optimizer plans from supervised answer counts."""

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Unit:
    """One indivisible training example, possibly containing two counterfactuals."""

    ids: tuple[str, ...]
    group: str
    kind: str
    n: int
    tokens: int
    source: str
    suite: str


def rate(stage, step, count):
    """Reference LR at 64 visual or 1,024 SFT updates. Scale boundaries for other sizes."""
    if not 1 <= step <= count or stage not in ("visual", "sft"):
        raise ValueError("Invalid stage or update")
    if stage == "visual":
        warm = max(1, round(count * 4 / 64))
        hold, peak = warm, 1e-5
    else:
        warm = max(1, round(count * 52 / 1024))
        hold, peak = max(warm, round(count * 640 / 1024)), 7e-6
    if step <= warm:
        return peak * step / warm
    if step <= hold:
        return peak
    cosine = 0.5 * (1 + math.cos(math.pi * (step - hold) / (count - hold)))
    return 1e-6 + (peak - 1e-6) * cosine


def units(rows):
    """Keep visual pairs together. Long SFT windows can go to different updates."""
    groups = defaultdict(list)
    for row in rows:
        key = row.get("unit_id", row["id"]) if row["part"] == "visual" else row["id"]
        groups[key].append(row)
    for key, docs in groups.items():
        d = docs[0]
        if len({(r["phase"], r["kind"], r.get("group")) for r in docs}) != 1:
            raise ValueError(f"Inconsistent phase, family or kind within {key}")
        yield Unit(
            tuple(r["id"] for r in docs),
            d.get("group") or key,
            d["kind"],
            sum(r["n"] for r in docs),
            sum(r["tokens"] for r in docs),
            d.get("src", ""),
            d.get("suite", ""),
        )


def subset(pool, capacity):
    """Fill a target by subset sum. Consider at most one unit per scene group."""
    paths = {0: []}
    seen = set()
    for item in pool:
        if item.group in seen or item.n > capacity:
            continue
        seen.add(item.group)
        for n, previous in list(paths.items()):
            k = n + item.n
            if k <= capacity and k not in paths:
                paths[k] = previous + [item]
                if k == capacity:
                    return paths[k]
    return paths[max(paths)]


def choose_sft(todo, capacity, phase, rng):
    """Anchor on the earliest unassigned example. Favor the target source and Long mix."""
    first = todo[0]
    long_ratio = {1: 0.25, 2: 0.40, 3: 0.55}.get(phase, 0.55)
    candidates = []
    for width, attempts in ((48, 10), (160, 8), (len(todo), 1)):
        pool = [x for x in todo[1:width] if x.group != first.group]
        for _ in range(attempts):
            rng.shuffle(pool)
            group = [first] + subset(pool, capacity - first.n)
            answers = sum(u.n for u in group)
            longs = sum(u.n for u in group if u.suite.lower() in ("long", "libero_10"))
            spar = sum(u.n for u in group if u.source == "SPAR")
            cost = sum(u.tokens for u in group)
            penalty = (
                max(0, cost - 76000) * 0.01
                + max(0, cost - 57000) / 2000
                + 0.35 * (abs(spar - answers * 30 / 64) + abs(longs - long_ratio * answers))
            )
            candidates.append(((capacity - answers, penalty), group))
        best, group = min(candidates, key=lambda c: c[0])
        if best[0] == 0 or width >= len(todo):
            return group
    return group


def visual_bins(items, capacity, rng):
    """Balance feedback decisions and expensive paired observations across a phase."""
    total = sum(u.n for u in items)
    count = max(math.ceil(total / capacity), max(Counter(u.group for u in items).values()))
    best = None
    best_score = None
    for _ in range(10):
        bins = [[] for _ in range(count)]
        families = [set() for _ in bins]
        used = [0] * count
        tokens = [0] * count
        by_kind = defaultdict(lambda: [0] * count)
        freq = Counter(x.group for x in items)
        order = list(items)
        rng.shuffle(order)
        order.sort(key=lambda x: (x.kind != "feedback", -x.n, -freq[x.group], -x.tokens))
        for x in order:
            valid = [
                j for j in range(len(bins)) if used[j] + x.n <= capacity and x.group not in families[j]
            ]
            amounts = by_kind[x.kind]
            if valid:
                j = min(
                    valid,
                    key=lambda k: (
                        (amounts[k], used[k], tokens[k])
                        if x.kind == "feedback"
                        else (used[k], amounts[k], tokens[k])
                    ),
                )
            else:
                j = len(bins)
                bins.append([])
                families.append(set())
                used.append(0)
                tokens.append(0)
                for values in by_kind.values():
                    values.append(0)
            bins[j].append(x)
            families[j].add(x.group)
            used[j] += x.n
            tokens[j] += x.tokens
            amounts[j] += x.n
        score = (len(bins), max(tokens))
        if best is None or score < best_score:
            best, best_score = bins, score
        if score[0] == count:
            break
    return [b for b in best if b]


def pack(ids, meta, token_cap=86016, padded_cap=131072):
    """Use independent dialogues, sorted into length bands within a single update."""
    micro, current = [], []
    tokens = 0
    for key in sorted(ids, key=lambda d: -meta[d]["tokens"]):
        n = meta[key]["tokens"]
        if not 0 < n <= min(token_cap, padded_cap):
            raise ValueError(f"Document {key} exceeds the microbatch budget")
        if current and (
            tokens + n > token_cap or (len(current) + 1) * meta[current[0]]["tokens"] > padded_cap
        ):
            micro.append(current)
            current, tokens = [], 0
        current.append(key)
        tokens += n
    if current:
        micro.append(current)
    return micro


def make_plan(rows, stage, source, capacity=64, seed=42, strict=False):
    """No silent duplication or dropped tails. Normalize each step by its actual answer count."""
    if not rows or capacity < 1 or stage not in ("visual", "sft"):
        raise ValueError("Expected a nonempty stream and positive capacity")
    rng = random.Random(seed)
    meta = {r["id"]: r for r in rows}
    if len(meta) != len(rows) or any(r["part"] != stage or r["n"] <= 0 for r in rows):
        raise ValueError("Duplicate document or invalid stage/answer count")
    phases = defaultdict(list)
    for u in units(rows):
        if u.n > capacity:
            raise ValueError(f"Unit {u.ids} needs {u.n} answers. Increase --answers-per-step.")
        phases[meta[u.ids[0]]["phase"]].append(u)
    batches = []
    for phase, todo in sorted(phases.items()):
        if stage == "visual":
            batches.extend(visual_bins(todo, capacity, rng))
            continue
        batches.extend(sft_bins(todo, capacity, phase, rng))
    steps = []
    visited = set()
    for i, batch in enumerate(batches, 1):
        ids = [d for u in batch for d in u.ids]
        phase = meta[ids[0]]["phase"]
        answers = sum(u.n for u in batch)
        if not 0 < answers <= capacity or (strict and answers != capacity):
            raise ValueError(
                f"{stage} update {i} has {answers}/{capacity} answers. Adjust the input mix."
            )
        if len({u.group for u in batch}) != len(batch) or visited.intersection(ids):
            raise ValueError("Invalid grouping or repeated document")
        visited.update(ids)
        counts = Counter()
        for u in batch:
            counts[u.kind] += u.n
            if stage == "sft":
                counts[u.source] += u.n
                counts[u.suite] += u.n
        lr = rate(stage, i, len(batches))
        steps.append(
            dict(
                step=i,
                stage=phase,
                lr=lr,
                merger_lr=lr / 2,
                answers=answers,
                tokens=sum(u.tokens for u in batch),
                labels=sum(meta[k]["labels"] for k in ids),
                image_slots=sum(meta[k]["images"] for k in ids),
                microbatches=pack(ids, meta),
                counts=dict(counts),
            )
        )
    if visited != set(meta):
        raise ValueError("Schedule coverage mismatch")
    return dict(source=source, steps=steps)


def sft_bins(items, capacity, phase, rng):
    """Preserve window order within each scene and revisit the packing near the tail."""

    # Only the first unassigned window of a scene can enter a batch. This rule
    # also prevents any shuffle of the candidate shortlist from reversing history.
    def ready(todo):
        by_scene = {}
        for u in todo:
            by_scene.setdefault(u.group, u)
        return list(by_scene.values())

    def remaining(todo, batch):
        selected = set(batch)
        return [u for u in todo if u not in selected]

    todo = list(items)
    prefix = []
    while len(todo) > 80:
        batch = choose_sft(ready(todo), capacity, phase, rng)
        if sum(u.n for u in batch) != capacity:
            break
        prefix.append(batch)
        todo = remaining(todo, batch)

    total = sum(u.n for u in todo)
    minimum = max(math.ceil(total / capacity), max(Counter(u.group for u in todo).values(), default=0))
    best = None
    for trial in range(60):
        left = list(todo)
        tail = []
        while left:
            pool = ready(left)
            if trial:
                rng.shuffle(pool)
                pool.sort(key=lambda x: x.n > capacity * 0.42, reverse=True)
            batch = choose_sft(pool, capacity, phase, rng)
            tail.append(batch)
            left = remaining(left, batch)
            if best and len(tail) >= len(best):
                break
        if not left and (best is None or len(tail) < len(best)):
            best = tail
        if len(best) == minimum or len(todo) > 200:
            break
    return prefix + best
