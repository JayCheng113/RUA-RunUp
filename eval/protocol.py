"""Panel validation independent of CUDA, vLLM and the simulator."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "eval/configs"
SUITES = {
    "libero_spatial": "Spatial",
    "libero_object": "Object",
    "libero_goal": "Goal",
    "libero_10": "Long",
}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


CONFIG = read(ROOT / "eval/configs/libero.json")


def key(row):
    return row["suite"], int(row["task_id"]), int(row["trial_id"])


def panel(path):
    """Expand the published index in its original order, preserving seed assignment."""
    path = Path(path)
    digests = CONFIG["panel_sha256"]
    digest = sha(path)
    if digest not in digests.values():
        raise ValueError(f"Unknown evaluation panel {path} ({digest})")
    obj = read(path)["env"]
    if digest == digests["libero_all.json"]:
        if obj["task_id"] != "0-9" or obj["trial_id"] != "0-49":
            raise ValueError("Unexpected task or initial-state range")
        rows = [
            (suite, t, i)
            for suite in obj["suite"]
            for t in range(10)
            for i in range(50)
        ]
        expected = {suite: 500 for suite in SUITES}
    else:
        rows = [
            (s, t, i)
            for group in obj
            for s in group["suite"]
            for t in group["task_id"]
            for i in group["trial_id"]
        ]
        expected = {suite: 160 if suite == "libero_10" else 80 for suite in SUITES}
    if len(set(rows)) != len(rows) or Counter(r[0] for r in rows) != expected:
        raise ValueError("Invalid evaluation panel")
    return rows
