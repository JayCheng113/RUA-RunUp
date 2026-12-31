"""Deterministic joint gripper and delayed-waypoint curriculum."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from . import language_prompts as g
from .language_prompts import SYSTEM, answer, instruction, user, vec
from .selection import save


def generate(steps=32, seed=42, *, reference=False):
    """Generate English dialogues. Each optimizer step contains 64 supervised commands."""
    if not __debug__:
        raise RuntimeError("Run Python without -O to keep geometry checks active")
    if steps < 1:
        raise ValueError("steps must be positive")
    SYS = (
        SYSTEM
        + " Remember a named waypoint until it is updated. Use its latest absolute XYZ coordinates only when explicitly asked to move to that name. A reminder or update itself does not move the arm."
    )

    SIZE = [4, 4, 4, 4, 12, 12, 24]
    # Each row governs two updates. Counts follow explicit, target, memory, correction, grasp.
    PLAN = [
        (48, 12, 0, 1, 3),
        (44, 12, 2, 3, 3),
        (37, 14, 2, 5, 6),
        (33, 14, 4, 7, 6),
        (28, 14, 4, 9, 9),
        (26, 12, 6, 11, 9),
        (23, 10, 6, 13, 12),
        (18, 8, 8, 15, 15),
    ]
    # Waypoint query delay bands in turns, followed by the counts in each band.
    BINS = [(2, 3), (4, 7), (8, 12), (16, 20)]
    QUOTAS = [
        (0, 0, 0, 0),
        (2, 0, 0, 0),
        (1, 1, 0, 0),
        (1, 2, 1, 0),
        (1, 1, 2, 0),
        (1, 2, 2, 1),
        (1, 2, 2, 1),
        (1, 2, 3, 2),
    ]

    # Reference batches use the original search constraints and selected draws.
    if reference:
        if (steps, seed) != (32, 42):
            raise ValueError("The reference curriculum has a fixed schedule and seeds")
        from .language_recipe import DRAWS, GRIP_COUNTS

    def counter(s, only=False):
        return Counter(dict(zip((1, -1, 0), GRIP_COUNTS[s - 1][int(only)])))

    def rng(*labels):
        return random.Random(repr([SEED, *labels]))

    def draw(v, r):
        a = list(v)
        r.shuffle(a)
        return a

    def valid(cmd, move, held):
        return not move and not held if cmd == -1 else not (move and held) if cmd == 1 else move

    def after(held, cmd):
        return held if not cmd else cmd < 0

    def triplets(s, r):
        n = PLAN[(s - 1) // 2][-1] // 3
        q = 5 if s % 2 else 6
        # A pickup set has a common empty grasp, a change in clearance and a change
        # in alignment. A delivery set contrasts empty/loaded and the destination.
        # Interleave pickup and delivery examples. Large sets need two pickup anchors.
        nx = r.randint(0, n) if n < 4 else r.randint(2, n)
        if reference:
            prev = counter(s)
            nx = max(nx, q + n - prev[1] - prev[-1])
            load_n = (1, 0, 1, 0, 1, 1, 1, 1, 1, 2, 1, 2, 2, 2, 2, 2)[s - 1]
            if n - nx != load_n:
                return
        high = max(0, n - 2)
        anchors = []
        for i in range(n):
            x = i < nx
            w = r.randint(75, 78) if i < high else r.randint(34, 66)
            if not x:
                w = r.randint(32, 60)
            small = r.randint(max(12, w - 24), w)
            slots = [
                (-1, False, False, small),
                (0, True, not x, small),
                (1, x, not x, r.randint(w + 1, 80) if x else small),
            ]
            for cmd, move, held, gap in slots:
                anchors.append(
                    dict(
                        role="grasp",
                        anchor=i,
                        cmd=cmd,
                        move=move,
                        held=held,
                        w=w,
                        gap=gap,
                        branch="pickup" if x else "load",
                    )
                )

        # A physically admissible path cover connects the matched triples into the
        # seven full episodes. There is a free translation before each new anchor.
        def ok(a, b):
            return (
                a["anchor"] != b["anchor"]
                and after(a["held"], a["cmd"]) == b["held"]
                and (
                    (a["cmd"] == 1 and 75 <= b["w"] <= 79 and b["w"] > a["w"])
                    or (a["cmd"] == -1 and b["w"] < a["w"] and b["w"] <= 66)
                    or (a["cmd"] == 0 and b["w"] == a["w"])
                )
            )

        chains = [[v] for v in anchors]
        while len(chains) > 7:
            options = [
                (i, j)
                for i, a in enumerate(chains)
                for j, b in enumerate(chains)
                if i != j
                and len(a) + len(b) <= 5
                and ok(a[-1], b[0])
                and sum(len(c) > 2 for k, c in enumerate(chains) if k not in (i, j))
                + int(len(a) + len(b) > 2)
                <= 3
            ]
            if not options:
                return
            i, j = r.choice(options)
            chains[i].extend(chains[j])
            chains.pop(j)
        chains.extend([[] for _ in range(7 - len(chains))])
        order = sorted(draw(range(7), r), key=lambda j: len(chains[j]), reverse=True)
        agents = [[] for _ in SIZE]
        ids = list(range(7))
        for j in order:
            choices = [k for k in ids if 2 * len(chains[j]) - 1 <= SIZE[k]]
            if not choices:
                return
            k = r.choice(choices)
            ids.remove(k)
            agents[k] = chains[j]
        # Fill additional active gripper slots with direct commands.
        starts = [(a[0]["held"] if a else r.random() < 0.15) for a in agents]
        baseW = [(a[0]["w"] if a else r.randint(36, 59)) for a in agents]
        states = [after(a[-1]["held"], a[-1]["cmd"]) if a else starts[j] for j, a in enumerate(agents)]
        capacity = [v - max(0, 2 * len(a) - 1) for v, a in zip(SIZE, agents)]
        if reference:
            mo = max(0, 2 * q - prev[1] - prev[-1] - nx)
            if mo > q - n:
                return
            mo = r.randint(mo, max(mo, min(q - n, 2 * q - prev[-1] - nx)))
        else:
            mo = r.randint(0, q - n)
        extra = (
            [(-1, False)] * (q - n)
            + [(0, True)] * (q - n)
            + [(1, True)] * mo
            + [(1, False)] * (q - n - mo)
        )
        for cmd, mov in draw(extra, r):
            choices = [i for i, c in enumerate(capacity) if c > 0 and valid(cmd, mov, states[i])]
            if not choices:
                return
            i = r.choices(choices, [capacity[j] ** 0.52 for j in choices])[0]
            agents[i].append(dict(role="explicit", cmd=cmd, move=mov))
            states[i] = after(states[i], cmd)
            capacity[i] -= 1
        if reference:
            # Recover the original per-step marginal while respecting state, motion and
            # the same set of active slots. A close while carrying is never permitted.
            groups = []
            for j, a in enumerate(agents):
                opts = []

                def choose(k, h, seq):
                    if k == len(a):
                        z = [v for ev, v in zip(a, seq) if ev["role"] == "grasp"]
                        cost = sum(v != ev["cmd"] for ev, v in zip(a, seq))
                        opts.append(((seq.count(1), seq.count(-1), z.count(1), z.count(-1)), cost, seq))
                        return
                    for cmd in [0, 1] if a[k]["move"] else [-1, 1]:
                        if valid(cmd, a[k]["move"], h):
                            choose(k + 1, after(h, cmd), seq + [cmd])

                choose(0, starts[j], [])
                if not opts:
                    return
                groups.append(opts)
            dp = {(0, 0, 0, 0): (0, [])}
            for opts in groups:
                new = {}
                for key, (cost, path) in dp.items():
                    for vals, add, seq in opts:
                        if key[0] + vals[0] > prev[1] or key[1] + vals[1] > prev[-1]:
                            continue
                        v = tuple(a + b for a, b in zip(key, vals))
                        if v not in new or new[v][0] > cost + add:
                            new[v] = (cost + add, path + [seq])
                dp = new
            gprev = counter(s, True)

            def loss(v):
                tgt = (
                    [gprev[k] * 3 * n / max(sum(gprev.values()), 1) for k in (1, -1, 0)]
                    if gprev
                    else [1, 1, 1]
                )
                obs = [v[2], v[3], 3 * n - v[2] - v[3]]
                return sum((a - b) ** 2 for a, b in zip(tgt, obs)) + 0.02 * dp[v][0]

            feasible = [v for v in dp if v[:2] == (prev[1], prev[-1])]
            if not feasible:
                return
            v = min(feasible, key=loss)
            for chain, seq in zip(agents, dp[v][1]):
                for e, val in zip(chain, seq):
                    e["prior"] = val
        # Match the three grasp branches including any following observed width.
        # A grasped object must fit, and a successful opening clears the threshold.
        for j, chain in enumerate(agents):
            for k, ev in enumerate(chain):
                if ev["role"] != "grasp":
                    continue
                nxt = chain[k + 1] if k + 1 < len(chain) else {}
                if nxt.get("role") == "grasp":
                    if ev["cmd"] < 0:
                        for t in anchors:
                            if t["anchor"] == ev["anchor"] and not (
                                t["cmd"] == 1 and t["branch"] == "pickup"
                            ):
                                t["gap"] = max(t["gap"], nxt["w"] + 1)
                    if ev["cmd"] == 1 and not ev["held"]:
                        ev["gap"] = min(ev["gap"], nxt["w"])
        for j, chain in enumerate(agents):
            for field in ("cmd", "prior") if reference else ("cmd",):
                w = baseW[j]
                for i, e in enumerate(chain):
                    if e[field] < 0:
                        w = 15
                    if e[field] == 1:
                        w = max(75, w + 1)
                    if field == "cmd" and i + 1 < len(chain) and chain[i + 1].get("role") == "grasp":
                        w = chain[i + 1]["w"]
                    if w > 80:
                        return
        return loss(v) if reference else 0, agents, starts, baseW

    def make_grip(s):
        r = rng("grip", s)
        choices = []
        for _ in range(10000):
            result = triplets(s, r)
            if result:
                choices.append(result)
                if not reference or len(choices) >= 32 or (result[0] < 0.15 and len(choices) > 5):
                    break
        if not choices:
            raise ValueError("No feasible gripper layout")
        return min(choices, key=lambda v: v[0])[1:]

    def layout(s, chains, r):
        E, T, M, C, G = PLAN[(s - 1) // 2]
        units = [[] for _ in SIZE]
        free = SIZE[:]

        def add(i, unit):
            assert len(unit) <= free[i]
            units[i].append(unit)
            free[i] -= len(unit)

        def pick(n):
            opts = [i for i, f in enumerate(free) if f >= n]
            if not opts:
                raise ArithmeticError("pack")
            return r.choices(opts, [free[i] for i in opts])[0]

        # Preposition to the next shared initial state, with no change to the gap.
        for j, chain in enumerate(chains):
            for k, e in enumerate(chain):
                q = [e.copy()]
                if e["role"] == "grasp" and k:
                    q.insert(0, dict(role="explicit", align=e["anchor"]))
                add(j, q)
        # When there is enough space vary where the first decision is placed.
        room = E - (sum(SIZE) - sum(free) - G)
        initial = set()
        for j in draw(range(7), r):
            if chains[j] and chains[j][0]["role"] == "grasp":
                if free[j] > 0 and room > 0 and r.random() < 0.56:
                    units[j][0].insert(0, dict(role="explicit", align=chains[j][0]["anchor"]))
                    free[j] -= 1
                    room -= 1
                else:
                    initial.add(j)
        laglist = []
        for (lo, hi), num in zip(BINS, QUOTAS[(s - 1) // 2]):
            laglist.extend([(lo, hi)] * num)
        for lo, hi in reversed(laglist):
            opts = [i for i, f in enumerate(free) if f > 0 and SIZE[i] > lo + int(i in initial)]
            if not opts:
                raise ArithmeticError("memory")
            j = r.choices(opts, [free[i] / SIZE[i] for i in opts])[0]
            add(j, [dict(role="memory", lag=(lo, hi))])
        d = max(C - T, C // 4 if s > 8 else 0)
        for n in [2] * d + [1] * (C - 2 * d) + [0] * (T - C + d):
            j = pick(n + 1)
            add(j, [dict(role="target")] + [dict(role="correction") for _ in range(n)])
        rows = []
        for j, u in enumerate(units):
            for _ in range(free[j]):
                add(j, [dict(role="explicit")])
            ordered = [a for a in u if "cmd" in a[-1]]
            blocks = [a for a in u if "cmd" not in a[-1]]
            for _ in range(80):
                st = ordered[:]
                pool = draw(blocks + [None] * (len(st) - int(j in initial)), r)
                if j in initial:
                    pool.insert(0, None)
                line = [v for b in pool for v in (b or st.pop(0))]
                if all(k >= e["lag"][0] for k, e in enumerate(line) if e["role"] == "memory"):
                    break
            else:
                raise ArithmeticError("lag")
            for k, e in enumerate(line):
                if e["role"] == "memory":
                    lo, hi = e["lag"]
                    e["put"] = k - r.randint(lo, min(k, hi))
            rows.append(line)
        slots = [e for row in rows for e in row if e["role"] == "target"]
        r.shuffle(slots)
        # Rotations are placed outside matched wrist-pose anchors.
        final = [max([i for i, e in enumerate(row) if e["role"] == "grasp"] + [-1]) for row in rows]
        rot = [
            e
            for j, row in enumerate(rows)
            for k, e in enumerate(row)
            if k > final[j] and e["role"] == "explicit" and "cmd" not in e and "align" not in e
        ]
        for e in r.sample(rot, min(len(rot), round(E * 0.155))):
            e["rot"] = True
        if s >= 13:
            rot = [
                e
                for j, row in enumerate(rows)
                for k, e in enumerate(row)
                if k > final[j] and e["role"] == "target"
            ]
            for e in r.sample(rot, min(3, len(rot))):
                e["rot"] = True
        modes = draw(
            [True] * (C // 2 if s >= 5 else 0) + [False] * (C - (C // 2 if s >= 5 else 0)),
            r,
        )
        for row in rows:
            for e in row:
                if e["role"] == "correction":
                    e["over"] = modes.pop()
        assert Counter(e["role"] for row in rows for e in row) == +Counter(
            dict(
                zip(
                    ["explicit", "target", "memory", "correction", "grasp"],
                    [E, T, M, C, G],
                )
            )
        )
        return rows

    def choose_offsets(s, rows, r):
        # Pair the true signed translations within each step. Signs vary across
        # steps, dimensions and waypoint names. Foils are drawn separately.
        pool = draw([e for row in rows for e in row if e["role"] == "memory"], r)
        for a, b in zip(pool[::2], pool[1::2]):
            v = [0] * 6
            n = 1 if s <= 5 else (r.choice([1, 2]) if s <= 9 else r.choice([1, 2, 2, 3]))
            for axis in r.sample(range(3), n):
                v[axis] = r.choice([-1, 1]) * (
                    10 * r.randint(2, 7) + (r.randint(1, 9) if s > 4 and r.random() < 0.55 else 0)
                )
            a["motion"] = v
            b["motion"] = [
                0
                if not x
                else (-1 if x > 0 else 1)
                * (10 * r.randint(2, 7) + (r.randint(1, 9) if s > 4 and r.random() < 0.55 else 0))
                for x in v
            ]
        for row in rows:
            for e in row:
                if e["role"] == "target":
                    e["axes"] = (
                        1 if s <= 4 else (r.choice([1, 1, 2]) if s <= 8 else r.choice([1, 2, 2, 3]))
                    )
                    e["decimal"] = s >= 3 and r.random() < min(0.7, 0.1 * s - 0.2)

    def delta(r, n, dec=False, rot=False):
        v = [0] * 6
        for i in r.sample(range(3, 6) if rot else range(3), n):
            mag = (
                10 * r.randint(5, 23)
                if rot
                else (10 * r.randint(2, 7) + (r.randint(1, 9) if dec else 0))
            )
            v[i] = r.choice([-1, 1]) * mag
        return v

    def pose(r):
        return [
            r.randrange(40, 57) * 10,
            r.randrange(-10, 11) * 10,
            r.randrange(14, 27) * 10,
        ]

    def mid(p):
        return all(lo <= v <= hi for v, (lo, hi) in zip(p, [(310, 665), (-215, 215), (85, 305)]))

    def geometric(row, points, r, s, angles):
        p = points[row[0]["anchor"]]["p"][:] if row[0]["role"] == "grasp" else pose(r) + angles
        goal = None
        ev = []
        for k, slot in enumerate(row):
            e = dict(slot, state=p[:])
            role = e["role"]
            if role == "grasp":
                a = points[e["anchor"]]
                assert p == a["p"]
                v = a["motion"] if e["move"] else [0] * 6
            elif "align" in e:
                dest = points[e["align"]]["p"]
                v = [x - y for x, y in zip(dest, p)]
                if not any(v[:3]) or any(v[3:]) or max(map(abs, v)) > 235:
                    raise ArithmeticError("alignment")
            elif role == "memory":
                v = e["motion"]
                other = g.shift(p, [-i for i in v])
                dest = g.shift(p, v)
                if not g.okay(other):
                    raise ArithmeticError("mirror")
                if any(
                    a["state"][:3] in (dest[:3], other[:3])
                    or a["goal"][:3] in (dest[:3], other[:3])
                    or a["v"][:3] in (v[:3], [-i for i in v[:3]])
                    for a in ev
                ):
                    raise ArithmeticError("answer repeated")
                if any((p[i] + v[i]) % 10 for i in range(3) if v[i] and s <= 4):
                    raise ArithmeticError("integer")
            elif role == "correction":
                v = [x - y for x, y in zip(goal, p)]
                assert any(v)
            elif e.get("move", True):
                rot = e.get("rot", False)
                for _ in range(140):
                    if role == "target":
                        v = delta(
                            r,
                            max(2, e["axes"]) if rot else e["axes"],
                            e["decimal"],
                            rot,
                        )
                    else:
                        v = delta(
                            r,
                            r.choice([1, 2, 2, 3, 3]),
                            s > 2 and r.random() < 0.28,
                            rot,
                        )
                    if (
                        not rot
                        and s <= 2
                        and role == "target"
                        and any(p[i] % 10 for i in range(3) if v[i])
                    ):
                        continue
                    if g.okay(g.shift(p, v)) and mid(g.shift(p, v)):
                        break
                else:
                    raise ArithmeticError("target")
            else:
                v = [0] * 6
            goal = g.shift(p, v)
            if not g.okay(goal):
                raise ArithmeticError("bound")
            e.update(goal=goal[:], v=v[:])
            ev.append(e)
            p = goal[:]
            if k + 1 < len(row) and row[k + 1]["role"] == "correction":
                double = k + 2 < len(row) and row[k + 2]["role"] == "correction"
                over = row[k + 1]["over"]
                for _ in range(40):
                    ax = [i for i, x in enumerate(v) if x]
                    if s <= 8:
                        ax = [r.choice(ax)]
                    rem = [0] * 6
                    for i in ax:
                        unit = 10 if i >= 3 or s <= 4 else 1
                        hi = min(
                            10 if i >= 3 else (2 if s <= 4 else 36),
                            int(abs(v[i]) * 0.72) // unit,
                        )
                        lo = 2 if double else 1
                        if hi < lo:
                            break
                        rem[i] = (1 if v[i] > 0 else -1) * (-1 if over else 1) * r.randint(lo, hi) * unit
                    else:
                        p = [x - y for x, y in zip(goal, rem)]
                        if g.okay(p):
                            break
                else:
                    raise ArithmeticError("feedback")
        return ev

    def design(s):
        chains, starts, gaps = make_grip(s)
        r = rng("design", s)
        for trial in range(1300 if reference else 180):
            try:
                rows = layout(s, chains, r)
                choose_offsets(s, rows, r)
                ang = g.start(r)[3:]
                pt = []
                for _ in range(PLAN[(s - 1) // 2][-1] // 3):
                    p = pose(r) + ang
                    for z in range(50):
                        d = delta(r, r.choice([1, 2, 2, 3]), s >= 5 and r.random() < 0.5)
                        if mid(g.shift(p, d)):
                            break
                    pt.append(dict(p=p, motion=d))
                actions = []
                for row in rows:
                    for z in range(50):
                        try:
                            actions.append(geometric(row, pt, r, s, ang))
                            break
                        except ArithmeticError:
                            pass
                    else:
                        raise ArithmeticError("bad lane")
                return actions, starts, gaps
            except ArithmeticError:
                pass
        raise ValueError(("packing", s))

    def apply_grips(s, j, row, h, w):
        result = []
        for k, e in enumerate(row):
            r = rng("gap", s, j, k)
            cmd = e.get("cmd", 0)
            ev = dict(e, state=e["state"] + [w], held=h, a=e["v"] + [cmd], required=None)
            nxt = next((f for f in row[k + 1 :] if "cmd" in f), {})
            desired = nxt["w"] if nxt.get("role") == "grasp" else None
            opening_room = 0
            for future in row[k + 1 :]:
                if future.get("cmd", 0) < 0:
                    break
                if future.get("cmd", 0) > 0:
                    opening_room += 1
            if e["role"] == "grasp":
                assert (h, w) == (e["held"], e["w"]), (s, j, k, h, w, e)
                gap = e["gap"]
                if h and cmd == 0 and e["branch"] == "load":
                    gap = r.randint(w + 1, min(80, w + 19))
                if not h:
                    if cmd == 1:
                        top = 80 - opening_room
                        if not w < gap <= top:
                            gap = r.randint(w + 1, top)
                    elif gap > w:
                        gap = r.randint(max(10, w - 25), w)
                ev["required"] = gap
            if cmd == 1:
                low = max(75, w + 1, ev["required"] if not h and ev["required"] else 0)
                hi = 80 - opening_room
                w = desired if desired and low <= desired <= hi else r.randint(low, hi)
                h = False
            elif cmd == -1:
                assert not h
                top = min(66, w - 1, (ev["required"] or 66) - 1)
                w = desired if desired and desired <= top else r.randint(min(9, top), top)
                h = True
            result.append(ev)
        return result

    def distractor(r, current, other, s):
        for _ in range(120):
            # Draw each foil from the same axis and precision distribution as
            # the real waypoint. Mixed integer/decimal displacements occur in both.
            n = 1 if s <= 5 else (r.choice([1, 2]) if s <= 9 else r.choice([1, 2, 2, 3]))
            alt = [0] * 3
            for axis in r.sample(range(3), n):
                alt[axis] = r.choice([-1, 1]) * (
                    10 * r.randint(2, 7) + (r.randint(1, 9) if s > 4 and r.random() < 0.55 else 0)
                )
            dest = g.shift(current[:3], alt)
            if (
                dest != other
                and all(lo <= x <= hi for x, (lo, hi) in zip(dest, g.BOUNDS))
                and not all(a + b == 2 * v for a, b, v in zip(dest, other, current))
            ):
                return dest
        raise AssertionError

    def bindings(s, j, row, draw_id):
        foils = rng("foils", draw_id, s, j)
        order = rng("order", draw_id, s, j)
        r = rng("named-v2", s, j)
        writes = []
        names = draw("ABCDEFGHIJKLMNOPQRSTUVWXYZ", r)
        count = 1 if s < 5 else (2 if s <= 6 else 3)
        # Reserve names for all future queries and their matched distractors
        # before assigning any optional reminders in this dialogue.
        reserved = count * sum(e["role"] == "memory" for e in row)
        if reserved > len(names):
            raise ValueError("Too many distinct waypoints for one dialogue")

        def bind(key, at, xyz, update=False, query=None):
            words = (
                ("Update waypoint " + key + " to " if update else "Remember waypoint " + key + " at ")
                + vec(xyz, 10)
                + " cm. "
            )
            writes.append((at, at if query is None else query, words, order.random()))

        for k, e in enumerate(row):
            if e["role"] != "memory":
                continue
            at = e["put"]
            update = e["revised"]
            reserved -= count
            # Alternative named waypoints receive edits on the same terms as the
            # requested one. Order, number of changed axes and displacement vary.
            keys = [names.pop() for i in range(count)]
            key = keys[0]
            e["name"] = key
            dest = e["goal"][:3]
            current = e["state"][:3]
            unused = [p["state"][:3] for p in row[: k + 1]] + [
                dest,
                [2 * x - y for x, y in zip(current, dest)],
            ]

            def foil():
                for _ in range(120):
                    f = distractor(foils, current, dest, s)
                    if f not in unused and all(
                        lo <= 2 * x - y <= hi for x, y, (lo, hi) in zip(current, f, g.BOUNDS)
                    ):
                        unused.append(f)
                        return f
                raise ValueError("no distractor")

            if update:
                first = r.randrange(at)
                for name in keys:
                    bind(name, first, foil())
            for name in keys:
                if name == key:
                    bind(name, at, dest, update, k)
                else:
                    bind(name, at, foil(), update)
            if s >= 9 and r.random() < 0.5 and len(names) > reserved:
                other = names.pop()
                extra = r.randint(at + 1, k - 1)
                bind(other, extra, foil())
        return sorted(writes, key=lambda w: w[-1])

    def words(s, j, k, e):
        if e["role"] == "memory":
            return "Move to saved waypoint " + e["name"] + "."
        if e["role"] == "grasp":
            r = rng("triple", s, e["anchor"])
        else:
            r = rng("text", s, j, k)
        q = instruction(e, r)
        if e["role"] == "explicit" and "cmd" in e and not e["a"][-1]:
            assert any(e["a"][:6])
            q += " Keep the gripper width unchanged."
        return q

    if reference:
        # Updates 1..16 chose 32 revisions jointly. Later blocks reused templates
        # 13..16 with independently screened seeds and a per-template revision quota.
        batches = []
        for template, SEED, draw_id, style, quota in DRAWS:
            rows, h, w = design(template)
            memories = [e for row in rows for e in row if e["role"] == "memory" and e["put"] > 0]
            batches.append((rows, h, w, memories))
        SEED = DRAWS[0][1]
        choices = [e for _, _, _, items in batches[6:16] for e in items]
        revised = {id(e) for e in rng("revision-selection").sample(choices, 32)}
        notation = {"I": "integer", "D": "decimal_all", "R": "decimal_rotation"}
        for step, ((s, SEED, draw_id, styles, quota), (rows, h, w, memories)) in enumerate(
            zip(DRAWS, batches, strict=True), 1
        ):
            if quota is not None:
                revised = {id(e) for e in rng("revision-selection", s).sample(memories, quota)}
            for j, row in enumerate(rows):
                for ev in row:
                    if ev["role"] == "memory":
                        ev["revised"] = id(ev) in revised
                uid = g.identity(("course", SEED, s, j))
                prompts = bindings(s, j, row, draw_id)
                events = apply_grips(s, j, row, h[j], w[j])
                messages = [dict(role="system", content=SYS)]
                for k, ev in enumerate(events):
                    prefix = "".join(a for early, _, a, _ in prompts if early == k)
                    messages.extend(
                        [
                            dict(role="user", content=user(ev["state"], prefix + words(s, j, k, ev))),
                            dict(role="assistant", content=answer(ev["a"], notation[styles[j]])),
                        ]
                    )
                yield dict(
                    sample_id=uid,
                    suite="synthetic",
                    task_id=rng(uid).randrange(10),
                    step=step,
                    types=[e["role"] for e in events],
                    messages=messages,
                    loss_message_indices=list(range(2, len(messages), 2)),
                )
        return

    for step in range(1, steps + 1):
        s = step if step <= 16 else 13 + (step - 17) % 4
        for attempt in range(80):
            SEED = (seed, step, attempt)
            try:
                rows, h, w = design(s)
                memories = [e for row in rows for e in row if e["role"] == "memory"]
                choose = rng("revisions")
                for e in memories:
                    e["revised"] = s >= 7 and e["put"] > 0 and choose.random() < 0.5
                # Reserve a short dialogue for the all-decimal style every second update.
                styles = ["decimal_rotation"] * 7
                stylist = rng("numeric-style")
                if s % 2:
                    styles[stylist.choice([4, 5])] = "integer"
                else:
                    decimal, a, b = stylist.sample(range(4), 3)
                    styles[decimal] = "decimal_all"
                    styles[a] = styles[b] = "integer"
                docs = []
                for j, row in enumerate(rows):
                    uid = g.identity(("language", SEED, s, j))
                    prompts = bindings(s, j, row, attempt)
                    events = apply_grips(s, j, row, h[j], w[j])
                    messages = [dict(role="system", content=SYS)]
                    for k, ev in enumerate(events):
                        prefix = "".join(a for early, _, a, _ in prompts if early == k)
                        q = words(s, j, k, ev)
                        messages.extend(
                            [
                                dict(role="user", content=user(ev["state"], prefix + q)),
                                dict(role="assistant", content=answer(ev["a"], styles[j])),
                            ]
                        )
                    docs.append(
                        dict(
                            id=uid,
                            sample_id=uid,
                            unit_id=uid,
                            kind="language",
                            src="synthetic",
                            suite="synthetic",
                            part="language",
                            phase=1 if step <= 16 else 2,
                            step=step,
                            types=[e["role"] for e in events],
                            n=len(events),
                            messages=messages,
                            loss_message_indices=list(range(2, len(messages), 2)),
                        )
                    )
                break
            except (ArithmeticError, ValueError):
                continue
        else:
            raise ValueError(f"No feasible synthetic geometry for step {step}")
        yield from docs


def reference_bytes():
    """Regenerate the published bytes without reading any released examples."""
    result = b"".join(
        (json.dumps(row, separators=(",", ":")) + "\n").encode() for row in generate(reference=True)
    )
    lock = json.loads((Path(__file__).resolve().parents[1] / "dataset/training_manifest.json").read_text())
    expected = lock["language/language.jsonl"]
    if hashlib.sha256(result).hexdigest() != expected:
        raise ValueError("Reference dialogue digest differs. Use CPython 3.12 and the pinned recipe.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", action="store_true", help="Rebuild the exact published English dialogues"
    )
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.reference:
        if args.steps != 32 or args.seed != 42:
            parser.error("Reference steps and random draws are fixed")
        data = reference_bytes()
        path = Path(args.output)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(data)
    else:
        save(args.output, generate(args.steps, args.seed))


if __name__ == "__main__":
    main()
