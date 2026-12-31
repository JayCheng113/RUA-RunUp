"""Local ledger for the pinned single-node protocol. No GPU imports here."""

import csv
import fcntl
import hashlib
import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from .cases import validate
from .protocol import CONFIG, PANELS, key, panel, read, sha

RUN = Path(os.environ.get("RUN", "."))
EPISODES = PANELS / "libero_all.json"
TEMP = CONFIG["temperature"]
THINK = CONFIG["thinking"]
MODE = "greedy_no_thinking"


@lru_cache(None)
def official():
    return [dict(suite=s, task_id=t, trial_id=i) for s, t, i in panel(EPISODES)]


def set_panel(digest):
    """Set the panel from an explicit CLI choice or the parent worker receipt."""
    global EPISODES
    files = [name for name, value in CONFIG["panel_sha256"].items() if value == digest]
    if len(files) != 1:
        raise ValueError("Unknown evaluation panel digest")
    EPISODES = PANELS / files[0]
    os.environ["EPISODES"] = str(EPISODES)
    official.cache_clear()


def save(path, value):
    temp = path.with_suffix(".tmp" + str(os.getpid()))
    temp.write_text(json.dumps(value, allow_nan=False) + "\n")
    temp.replace(path)


@contextmanager
def exclusive(path, nonblocking=False):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield


def target(step, i):
    return RUN / str(step) / f"case-{i:03d}"


def selection():
    """Filter the queue, never the upstream rows used by the agent."""
    return validate(read(RUN / "checked.json"), len(official()))


def indices(spec):
    return spec["case_indices"] if spec else range(len(official()))


def check_index(i, spec):
    if type(i) is not int or i not in indices(spec):
        raise ValueError(f"Case {i} is outside the active selection")


def priority(i):
    """Prioritize longer episodes without changing the dataset index used for seeding."""
    suite, task, trial = key(official()[i])
    if len(official()) == 400:
        return (
            ["libero_10", "libero_goal", "libero_object", "libero_spatial"].index(suite),
            i % (16 if suite == "libero_10" else 8),
            i,
        )
    rank = (trial * 37 + task * 17) % 50
    return (rank - (4 if suite == "libero_10" else 0), task, suite)


def record_digest(folder, i, row, env):
    """Bind the verdict to the simulator, tool calls, timings and attempt history."""
    content = {k: v for k, v in row.items() if k != "record_sha256"}
    raw = {
        name: (folder / name).read_bytes()
        for name in ("native.json", "turn_stats.json", "actions.jsonl", "attempts.json")
    }
    attempts = json.loads(raw["attempts.json"])
    if not (
        attempts
        and all(a["attempt_id"] == n for n, a in enumerate(attempts, 1))
        and all(a["status"] == "interrupted" and a["reason"] for a in attempts[:-1])
        and attempts[-1]["status"] == "finished"
        and attempts[-1]["success"] is row["success"]
        and attempts[-1]["reason"] == row["reason"]
        and attempts[-1]["gpu"] == row["gpu"]
        and len(attempts) == row["attempt_id"]
    ):
        raise ValueError(f"Case {i} has inconsistent attempts")
    native = json.loads(raw["native.json"])
    stats = json.loads(raw["turn_stats.json"])
    rewards = native["chunk_rewards"]
    if not (
        native["env"] == env
        and native["success"] is row["success"]
        and native["uid"] == row["uid"]
        and native["num_chunks"] == len(rewards) == row["turns"]
        and native["executed_steps"] == len(native["actions"]) == row["native_steps"]
        and (bool(native["done"]) and bool(rewards) and rewards[-1] > 0) == row["success"]
    ):
        raise ValueError(f"Case {i} has an inconsistent simulator trace")
    if not (
        isinstance(stats, list)
        and len(stats) == row["assistant_turns"]
        and sum(x["thinking"] for x in stats) == row["thinking_tokens"]
        and sum(x["answer"] for x in stats) == row["answer_tokens"]
        and round(sum(x["sec"] for x in stats), 4) == row["generation_seconds"]
    ):
        raise ValueError(f"Case {i} has inconsistent turn measurements")
    actions = [json.loads(line) for line in raw["actions.jsonl"].splitlines()]
    if not (
        len(actions) == row["turns"] + 1
        and actions[0]["action"] is None
        and all(x["env"] == env and x["uid"] == row["uid"] for x in actions)
        and all(x["action"] is not None for x in actions[1:])
        and sum(x["executed"] for x in actions[1:]) == row["native_steps"]
        and actions[-1]["success"] is row["success"]
    ):
        raise ValueError(f"Case {i} has an inconsistent action log")
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}
    blob = json.dumps([content, digests], sort_keys=True, allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def verify(folder, step, i, row, env, checked, spec, *, committing=False):
    if row.get("selection_sha256") != (spec or {}).get("selection_sha256"):
        raise ValueError(f"Case {i} belongs to a different selection")
    expected = checked["models"][str(step)]["sha"]
    if not (
        row["index"] == i
        and row["model"] == str(step)
        and row["model_sha"] == expected
        and row["requests"] > 0
        and row["raw_tokens"] > 0
        and type(row["success"]) is bool
        and key(row) == key(env)
        and 0 <= row["native_steps"] <= CONFIG["native_step_limits"][row["suite"]]
        and row["mode"] == MODE
        and row["temperature"] == TEMP
        and row["thinking"] is THINK
        and row["assistant_turns"] > 0
        and row["thinking_tokens"] == 0
    ):
        raise ValueError(f"Case {i} has an invalid model, sample, verdict or decoding profile")
    digest = record_digest(folder, i, row, env)
    if committing:
        return dict(row, record_sha256=digest)
    if row.get("record_sha256") != digest:
        raise ValueError(f"Case {i} has a changed or missing record checksum")
    return row


def _unfinished_attempts(journal):
    """A missing result cannot turn a recorded verdict into a retry."""
    attempts = read(journal)
    if any(entry["status"] == "finished" for entry in attempts):
        raise ValueError(f"Missing committed result.json for finished attempt at {journal.parent}")
    return attempts


def records(run, step, checked, starts, spec):
    """Recheck the original evidence for every committed start, even after a crash."""
    result = []
    selected = spec["case_indices"] if spec else range(len(starts))
    base = run / str(step)
    allowed = {base / f"case-{i:03d}" for i in selected}
    if any(p.parent not in allowed for p in base.glob("case-*/result.json")):
        raise ValueError("Unexpected results outside the selected cases")
    for i in selected:
        path = base / f"case-{i:03d}" / "result.json"
        if path.is_file():
            try:
                result.append(verify(path.parent, step, i, read(path), starts[i], checked, spec))
            except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                raise ValueError(f"Corrupt committed case at {path.parent}: {exc}") from exc
        elif (journal := path.with_name("attempts.json")).exists():
            _unfinished_attempts(journal)
    return result


def verified(step):
    return records(RUN, step, read(RUN / "checked.json"), official(), selection())


def interrupted(step, i, reason):
    """Close a failed claim. A result receipt, when present, always takes precedence."""
    folder = target(step, i)
    path = folder / "attempts.json"
    if path.exists() and not (folder / "result.json").exists():
        entries = _unfinished_attempts(path)
        if entries[-1]["status"] == "started":
            entries[-1].update(status="interrupted", reason=reason, detected_at=time.time())
            save(path, entries)


def begin(step):
    done = {r["index"] for r in verified(step)}
    todo = sorted(set(indices(selection())) - done, key=priority)
    if todo and any((RUN / name).exists() for name in ("complete.json", "subset-complete.json")):
        raise ValueError("Missing committed case in a completed run")
    for i in todo:
        interrupted(step, i, "missing_completion_on_resume")
    save(RUN / str(step) / "queue.json", dict(todo=todo, claimed={}, completed=len(done)))
    return todo


def claim(step, gpu):
    path = RUN / str(step) / "queue.json"
    with exclusive(RUN / "state.lock"):
        queue = read(path)
        if not queue["todo"]:
            return None
        i = queue["todo"].pop(0)
        check_index(i, selection())
        folder = target(step, i)
        folder.mkdir(exist_ok=True)
        if (folder / "result.json").exists():
            raise FileExistsError(folder / "result.json")
        journal = folder / "attempts.json"
        attempts = _unfinished_attempts(journal) if journal.exists() else []
        attempts.append(
            dict(attempt_id=len(attempts) + 1, gpu=gpu, status="started", started_at=time.time())
        )
        save(journal, attempts)
        queue["claimed"][str(i)] = gpu
        save(path, queue)
        return i


def commit(step, gpu, i, row):
    path = RUN / str(step) / "queue.json"
    with exclusive(RUN / "state.lock"):
        queue = read(path)
        owner = queue["claimed"].pop(str(i))
        if owner != gpu:
            raise RuntimeError(f"Case {i} is assigned to GPU {owner}")
        dest = target(step, i) / "result.json"
        if dest.exists():
            raise FileExistsError(dest)
        spec = selection()
        if spec:
            row = dict(row, selection_sha256=spec["selection_sha256"])
        journal = dest.parent / "attempts.json"
        attempts = _unfinished_attempts(journal)
        if attempts[-1]["status"] != "started" or attempts[-1]["gpu"] != gpu:
            raise ValueError(f"No active attempt on GPU {gpu} for case {i}")
        attempts[-1].update(
            status="finished", success=row["success"], reason=row["reason"], finished_at=time.time()
        )
        save(journal, attempts)
        row = dict(row, gpu=gpu, attempt_id=len(attempts))
        checked = read(RUN / "checked.json")
        save(dest, verify(dest.parent, step, i, row, official()[i], checked, spec, committing=True))
        queue["completed"] += 1
        save(path, queue)


def export(rows, filename, extra=()):
    """CSV output with numeric verdicts and blank inapplicable events."""
    fields = ("suite", "task_id", "trial_id", "success", *extra)
    temp = RUN / (filename + ".part")
    with temp.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {name: int(row[name]) if type(row[name]) is bool else row[name] for name in fields}
            )
    temp.replace(RUN / filename)


def finish(step, emit=True):
    rows = verified(step)
    spec = selection()
    count = len(indices(spec))
    if len(rows) != count:
        raise RuntimeError(f"{len(rows)}/{count} verified results. Resume with the same RUN.")

    def tally(subset):
        return dict(episodes=len(subset), success=sum(r["success"] for r in subset))

    summary = dict(
        **tally(rows),
        state="complete",
        mode=MODE,
        checkpoint_step=step,
        model_sha=rows[0]["model_sha"],
        panel_sha256=sha(EPISODES),
        checked_sha256=sha(RUN / "checked.json"),
        suites={s: tally([r for r in rows if r["suite"] == s]) for s in CONFIG["native_step_limits"]},
        failures=dict(Counter(r["reason"] for r in rows if not r["success"])),
        completed_at=time.time(),
        requests=sum(r["requests"] for r in rows),
        attempts=sum(r["attempt_id"] for r in rows),
    )
    prefix = "subset-" if spec else ""
    extra = ()
    if spec:
        summary.update(**spec, success_pct=100 * summary["success"] / count)
        summary["suites"] = {s: stats for s, stats in summary["suites"].items() if stats["episodes"]}
        extra = ("scope", "index", "selection_sha256")
    finished = RUN / str(step) / (prefix + "finished.json")
    save(finished, rows)
    if spec:
        rows = [dict(r, scope=spec["scope"]) for r in rows]
    export(
        rows,
        prefix + "metrics.csv",
        (
            *extra,
            "reason",
            "turns",
            "assistant_turns",
            "native_steps",
            "requests",
            "raw_tokens",
            "generation_seconds",
            "seconds",
            "attempt_id",
        ),
    )
    export(rows, prefix + "outcomes.csv", extra)
    summary.update(
        finished_sha256=sha(finished),
        outcomes_sha256=sha(RUN / (prefix + "outcomes.csv")),
        metrics_sha256=sha(RUN / (prefix + "metrics.csv")),
    )
    save(RUN / (prefix + "complete.json"), summary)
    if emit:
        print(json.dumps(summary, indent=2))
