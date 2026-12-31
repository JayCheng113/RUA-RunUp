"""Validated replay schema, portable media references and action-only supervision."""

import argparse
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from .language_prompts import packed

AXES = "Use the robot base frame. In the fixed view, +x points down and +y points left. +z points up. All distances are in centimeters."


@lru_cache(maxsize=512)
def system_prompt(task):
    """Load the upstream robot protocol and LIBERO camera conventions."""
    root = Path(__file__).resolve().parents[1] / "third_party/TurboRUA/turborua/envs"
    system = (root / "system_prompt.md").read_text(encoding="utf-8")
    environment = (root / "libero/environment_prompt.md").read_text(encoding="utf-8")
    return system.replace(
        "{environment}", "## ENVIRONMENT\n\n" + environment.strip() + "\n\n"
    ).replace("{instruction}", task)


def digest(*parts):
    content = json.dumps(
        parts,
        separators=(",", ":"),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    return hashlib.sha256(content.encode()).hexdigest()[:24]


def load(path):
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}, line {line_number}: {error}") from error


def save(path, docs):
    """Refuse existing paths. Roll back the new file if generation fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    examples = 0
    with path.open("x", encoding="utf-8") as stream:
        try:
            for doc in docs:
                if doc["id"] in seen:
                    raise ValueError("duplicate document ID")
                seen.add(doc["id"])
                indices = doc["loss_message_indices"]
                if (
                    not indices
                    or indices != sorted(set(indices))
                    or any(
                        i < 0
                        or i >= len(doc["messages"])
                        or doc["messages"][i]["role"] != "assistant"
                        for i in indices
                    )
                ):
                    raise ValueError("Invalid loss_message_indices")
                if len(indices) != doc["n"]:
                    raise ValueError("Inconsistent number of supervised turns")
                examples += len(indices)
                stream.write(
                    json.dumps(
                        doc, separators=(",", ":"), allow_nan=False, ensure_ascii=False
                    )
                    + "\n"
                )
            if not seen:
                raise ValueError("No eligible training records")
        except BaseException:
            stream.close()
            path.unlink()
            raise
    print(f"{path}: {len(seen)} documents, {examples} answers")


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input", required=True, type=Path, help="JSONL of validated replays"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New JSONL destination"
    )
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--min-distance",
        default=0.5,
        type=float,
        help="Exclude starts within this distance (cm) of held-out scenes",
    )
    parser.add_argument(
        "--exclude-images", type=Path, help="One decoded-RGB SHA-256 per line"
    )
    return parser


def excluded(path):
    if path is None:
        return set()
    names = set(Path(path).read_text().split())
    if not all(is_hash(v) for v in names):
        raise ValueError("Expected a list of lowercase SHA-256 digests")
    return names


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def vector(v, n=7):
    return isinstance(v, list) and len(v) == n and all(number(x) for x in v)


def eligible(rows, min_distance=0.5, exclude_images=()):
    """Exclude held-out groups across sources. Invalid measurements in accepted replays are errors."""
    if not number(min_distance) or min_distance < 0:
        raise ValueError("min_distance must be finite and nonnegative")
    seen = set()
    blocked = set()
    accepted = []
    for row in rows:
        for key in ("id", "src", "suite", "group", "task"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError("Missing or invalid replay field " + key)
        sid = row["id"]
        if sid in seen:
            raise ValueError(f"Duplicate replay ID {sid}")
        seen.add(sid)
        group = row["group"]
        distance = row.get("min_eval_distance_cm")
        if not number(distance) or distance < 0:
            raise ValueError(f"{sid} requires min_eval_distance_cm")
        if distance <= min_distance or row.get("held_out") or row.get("overlap"):
            blocked.add(group)
        turns = row.get("turns", [])
        for t in turns:
            if any(h in exclude_images for h in t.get("images", [])):
                blocked.add(group)
        if row.get("validated") is not True or row.get("success") is not True:
            continue
        if "source_kind" in row and row["source_kind"] not in ("teacher", "expert"):
            raise ValueError(f"{sid} needs a teacher or expert source")
        if "tokens" in row and (type(row["tokens"]) is not int or row["tokens"] <= 0):
            raise ValueError(f"{sid} expected a positive integer token count")
        if not turns:
            raise ValueError(f"Empty replay {sid}")
        for j, t in enumerate(turns):
            if not all(vector(t.get(name)) for name in ("state", "action", "after")):
                raise ValueError(f"{sid} turn {j} requires three finite 7D vectors")
            if t["state"][6] < 0 or t["after"][6] < 0:
                raise ValueError(f"{sid} turn {j} negative measured width")
            if j and t["state"] != turns[j - 1]["after"]:
                raise ValueError(f"{sid} turn {j} discontinuous measured state")
            if (
                not isinstance(t.get("images"), list)
                or len(t["images"]) != 2
                or not all(is_hash(h) for h in t["images"])
            ):
                raise ValueError(f"{sid} turn {j} requires two RGB SHA-256 digests")
            if not isinstance(t.get("supervised", True), bool):
                raise ValueError("Expected boolean supervised")
            if t.get("intervention_actions") and t.get("supervised", True):
                raise ValueError("Injected motion must be masked")
            if "progress" in t and (
                not number(t["progress"]) or not 0 <= t["progress"] <= 1
            ):
                raise ValueError(f"{sid} turn {j} invalid progress")
            for field in ("objects", "objects_after"):
                for obj in t.get(field, {}).values():
                    if (
                        not vector(obj.get("xyz"), 3)
                        or type(obj.get("held")) is not bool
                    ):
                        raise ValueError(f"{sid} turn {j} invalid object evidence")
        accepted.append(row)
    return [r for r in accepted if r["group"] not in blocked]


def text(value):
    return {"type": "text", "text": value}


def views(t):
    parts = []
    for label, h in zip(["agentview", "wrist"], t["images"]):
        parts.extend(
            [text("[" + label + "]"), {"type": "image", "path": "images/" + h + ".png"}]
        )
    return parts


def canonical(a):
    return [int(x) if int(x) == x else x for x in a]


def control(row, selected, begin=0):
    messages = [{"role": "system", "content": system_prompt(row["task"])}]
    for t in row["turns"][begin : max(selected) + 1]:
        observation = (
            json.dumps(packed(t["state"]))
            + "\n\nThe current camera frames follow. End your response with one json block containing the next action."
        )
        action = "```json\n" + json.dumps(packed(canonical(t["action"]))) + "\n```"
        messages.extend(
            [
                dict(role="user", content=[text(observation), *views(t)]),
                dict(role="assistant", content=action),
            ]
        )
    return messages


def document(row, part, phase, kind, messages, loss, unit_id=None, **extra):
    identifier = digest(part, kind, row["id"], messages, loss)
    return dict(
        id=identifier,
        part=part,
        phase=phase,
        kind=kind,
        src=row["src"],
        suite={
            "libero_10": "Long",
            "libero_object": "Object",
            "libero_goal": "Goal",
            "libero_spatial": "Spatial",
        }.get(row["suite"], row["suite"]),
        sid=row["id"],
        group=row["group"],
        unit_id=unit_id or identifier,
        n=len(loss),
        messages=messages,
        loss_message_indices=loss,
        **extra,
    )
