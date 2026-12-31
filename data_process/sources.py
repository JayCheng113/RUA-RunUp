"""Resolve TurboRUA dialogues and SPAR Parquet demonstrations against local LIBERO resets."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from .language_prompts import KEYS
from .replay import SUITES, _rgb, scene, setup_mesa
from .selection import load


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("Repeated field in EEF JSON")
    return dict(items)


def vector(x):
    if set(x) != {"arm", "gripper"} or set(x["arm"]) != set(KEYS[:6]) or set(x["gripper"]) != {"width"}:
        raise ValueError("Expected all seven EEF coordinates")
    values = [x["arm"][k] for k in KEYS[:6]] + [x["gripper"]["width"]]
    if not all(type(n) in (float, int) and math.isfinite(n) for n in values):
        raise ValueError("Non-numeric EEF value")
    return values


def dialogue(row):
    """Read the answer body only. Keep all actions for replay, even source-masked ones."""
    messages = row["messages"]
    if isinstance(messages, str):
        messages = json.loads(messages)
    if len(messages) < 3 or len(messages) % 2 == 0 or messages[0]["role"] != "system":
        raise ValueError("Incomplete robot conversation")
    _, marker, task = messages[0]["content"].rpartition("## TASK")
    if not marker or not task.strip():
        raise ValueError("Missing task instruction")
    selected = row.get("loss_message_indices")
    masked = row.get("masked_turns") or []
    valid = set(range(2, len(messages), 2))
    if selected is None:
        selected = sorted(valid - {2 * j + 2 for j in masked})
    if not selected or not set(selected) <= valid or len(selected) != len(set(selected)):
        raise ValueError("Invalid source supervision mask")
    if masked and (
        len(set(masked)) != len(masked) or {2 * j + 2 for j in masked} != valid - set(selected)
    ):
        raise ValueError("Source masks disagree")
    actions = []
    states = []
    for q, a in zip(messages[1::2], messages[2::2]):
        if q["role"] != "user" or a["role"] != "assistant":
            raise ValueError("User/assistant order changed")
        parts = q["content"]
        if (
            len(parts) != 5
            or [parts[i].get("text") for i in (1, 3)] != ["[agentview]", "[wrist]"]
            or any(parts[i]["type"] != "image" for i in (2, 4))
        ):
            raise ValueError("Expected agentview followed by wrist")
        states.append(vector(json.loads(parts[0]["text"].splitlines()[0], object_pairs_hook=unique)))
        fence = chr(96) * 3
        text = a["content"].strip()
        if not text.startswith(fence + "json\n") or not text.endswith("\n" + fence):
            raise ValueError("Each assistant content field must contain one fenced JSON action")
        actions.append(vector(json.loads(text[8:-4], object_pairs_hook=unique)))
    supervised = [i in selected for i in range(2, len(messages), 2)]
    return (
        dict(task=task.strip(), actions=actions, supervised=supervised),
        states[0],
        messages[1]["content"][2::2],
    )


def turbo_kind(sid):
    if sid.startswith("teacher-"):
        return "teacher"
    if sid.startswith(("expert_libero_official-", "expert_extra-")):
        return "expert"
    return None


def rgb(raw):
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as image:
        if image.size != (512, 512):
            raise ValueError("Expected 512 by 512 source views")
        return np.asarray(image.convert("RGB"))


def mae(frames, source):
    import numpy as np

    return max(
        float(np.abs(a.astype(np.float32) - b).mean()) for a, b in zip(frames, source, strict=True)
    )


def media(views, root):
    result = []
    for ref in views:
        path = (root / ref["path"]).resolve(strict=True)
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Media reference escapes its dataset root")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise ValueError("PNG digest differs from annotation")
        result.append(rgb(raw))
    return result


def task_stems():
    env, _, _ = setup_mesa()
    lookup = {}
    for suite in sorted(SUITES):
        benchmark = env(suite, 0, 0)._benchmark()
        for i in range(10):
            lookup[suite, Path(benchmark.get_task_bddl_file_path(i)).stem] = i
    if len(lookup) != 40:
        raise ValueError("Unexpected LIBERO task catalogue")
    return lookup


def reset(group):
    import numpy as np

    init = group["states"][0]
    if not np.isfinite(init).all() or not np.array_equal(group.attrs["init_state"], init):
        raise ValueError("LIBERO reset and first recorded state differ")
    return init.tolist()


def turbo(files, demos, lookup, media_root, counts):
    import h5py

    by_task = defaultdict(list)
    for path in files:
        for row in load(path):
            sid = row["sample_id"]
            kind = turbo_kind(sid)
            if not kind or row["suite"] not in SUITES:
                counts["unselected_source"] += 1
                continue
            item, initial, views = dialogue(row)
            item.update(
                id="turbo-" + sid,
                source_kind=kind,
                src="TurboRUA",
                suite=row["suite"],
                task_id=int(row["task_id"]),
            )
            by_task[row["suite"], int(row["task_id"])].append(
                (item, initial, views, media_root or path.parent)
            )
    task_names = {(s, i): name for (s, name), i in lookup.items()}
    for (suite, tid), rows in sorted(by_task.items()):
        stem = task_names[suite, tid]
        candidates = defaultdict(list)
        for item, initial, views, root in rows:
            candidates[tuple(initial)].append((item, media(views, root)))
        matches = defaultdict(list)
        with h5py.File(demos / suite / (stem + "_demo.hdf5"), "r") as h:
            for group in h["data"].values():
                init = reset(group)
                with scene(suite, tid, init) as (env, controller, obs):
                    nearby = candidates.get(tuple(vector(controller.state(env.scene, obs))))
                    if not nearby:
                        continue
                    frames = _rgb(env)
                    for item, images in nearby:
                        if mae(frames, images) <= 0.5:
                            matches[item["id"]].append(init)
        for item, *_ in rows:
            found = matches[item["id"]]
            if len(found) != 1:
                counts["ambiguous_reset" if found else "unmatched_reset"] += 1
                continue
            yield dict(item, init=found[0])


def local_xml(text):
    """Resolve recorded asset paths only inside the installed simulator asset trees."""
    import robosuite
    from libero.libero import get_libero_path

    if isinstance(text, bytes):
        text = text.decode()
    doc = ET.fromstring(text)
    if doc.tag != "mujoco":
        raise ValueError("Expected a MuJoCo scene")
    for node in doc.iter():
        file = node.get("file")
        if not file:
            continue
        if "/robosuite/" in file:
            base = Path(robosuite.__file__).resolve().parent
            tail = file.rsplit("/robosuite/", 1)[1]
        elif "/assets/" in file:
            base = Path(get_libero_path("assets")).resolve()
            tail = file.rsplit("/assets/", 1)[1]
        else:
            raise ValueError("Unknown asset root in LIBERO XML")
        path = (base / tail).resolve(strict=True)
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError("Scene asset escapes the simulator tree")
        node.set("file", str(path))
    return ET.tostring(doc, encoding="unicode")


def spar_views(suite, tid, group, init):
    """Check the source's unstabilized scene before replay in the common controller."""
    import numpy as np

    Env, Controller, _ = setup_mesa()
    env = Env(suite, tid, 0)
    try:
        bddl = Path(env._benchmark().get_task_bddl_file_path(tid))
        xml = local_xml(group.attrs["model_file"])
        with tempfile.TemporaryDirectory() as tmp, env._skip_setup_rendering():
            if (
                'name="salad_dressing_1_main"' in xml
                and 'name="new_salad_dressing_1_main"' not in xml
                and "new_salad_dressing_1 - new_salad_dressing" in bddl.read_text()
            ):
                corrected = Path(tmp) / bddl.name
                corrected.write_text(bddl.read_text().replace("new_salad_dressing", "salad_dressing"))
                bddl = corrected
            env.scene = env._scene_cls(
                bddl_file_name=str(bddl),
                camera_heights=512,
                camera_widths=512,
                hard_reset=False,
            )
            env.scene.seed(env.SEED)
            env.scene.reset()
            env.scene.reset_from_xml_string(xml)
            env.scene.sim.reset()
            obs = env.scene.set_init_state(np.array(init))
            direction = 1.0 if group["actions"][0, -1] < 0 else -1.0
            env.scene.robots[0].gripper.current_action = np.array([direction, -direction])
            state = vector(Controller.state(env.scene, obs))
        return state, _rgb(env)
    finally:
        env._close_scene()


def spar(files, demos, lookup, counts):
    import h5py
    import pyarrow.parquet as pq

    for path in files:
        data = pq.ParquetFile(path)
        for batch in data.iter_batches(
            batch_size=4,
            columns=["id", "messages", "masked_turns", "replay_success", "images"],
        ):
            for row in batch.to_pylist():
                family, suite, stem, demo = row["id"].split("/")
                if family != "libero" or (suite, stem) not in lookup or not row["replay_success"]:
                    counts["unselected_source"] += 1
                    continue
                if not re.fullmatch("demo_[0-9]+", demo):
                    raise ValueError("Invalid LIBERO demo ID")
                item, initial, views = dialogue(row)
                tid = lookup[suite, stem]
                if [b["image_index"] for b in views] != [0, 1]:
                    raise ValueError("Unexpected initial frame indices")
                images = [rgb(v["bytes"]) for v in row["images"][:2]]
                with h5py.File(demos / suite / (stem + "_demo.hdf5"), "r") as h:
                    group = h["data"][demo]
                    init = reset(group)
                    actual, frames = spar_views(suite, tid, group, init)
                if actual != initial or mae(frames, images) > 2:
                    counts["source_mismatch"] += 1
                    continue
                yield dict(
                    item,
                    id="spar-" + row["id"],
                    src="SPAR",
                    suite=suite,
                    task_id=tid,
                    init=init,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--turborua",
        type=Path,
        nargs="+",
        default=[],
        help="Teacher and expert train.jsonl files",
    )
    parser.add_argument(
        "--media-root",
        type=Path,
        help="Override the parent of each JSONL as root of media/",
    )
    parser.add_argument("--spar", type=Path, nargs="+", default=[], help="SPAR LIBERO Parquet shards")
    parser.add_argument(
        "--demos",
        type=Path,
        required=True,
        help="Parent of the four LIBERO suite folders",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSONL file to feed to data_process.replay",
    )
    parser.add_argument(
        "--reference-dataset",
        type=Path,
        help="Match all admitted TurboRUA and SPAR demonstrations to the public release",
    )
    args = parser.parse_args()
    allowed = None
    if args.reference_dataset:
        from .provenance import accepted, decisions, resolve

        if not args.turborua or not args.spar:
            parser.error("Historical selection requires both sources")
        allowed = accepted(decisions(args.reference_dataset))
    if not args.turborua and not args.spar:
        parser.error("Supply at least one dataset")
    if args.output.exists():
        parser.error("Choose a new output file")
    lookup = task_stems()
    counts = Counter()
    seen = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "resolved.jsonl"
        with staged.open("w", encoding="utf-8") as out:
            for rows in (
                turbo(args.turborua, args.demos, lookup, args.media_root, counts)
                if args.turborua
                else (),
                spar(args.spar, args.demos, lookup, counts) if args.spar else (),
            ):
                for item in rows:
                    if allowed is not None:
                        item = resolve(item, allowed)
                        if item is None:
                            counts["outside_reference"] += 1
                            continue
                    if item["id"] in seen:
                        raise ValueError("Duplicate source ID")
                    seen.add(item["id"])
                    counts[item["src"]] += 1
                    out.write(json.dumps(item, allow_nan=False) + "\n")
        print(json.dumps(counts, indent=2))
        if not seen:
            raise ValueError("No source rows matched a demonstration")
        if allowed is not None:
            missing = {r["id"] for r in allowed.values()} - seen
            if missing:
                raise ValueError(
                    f"{len(missing)} released sources unresolved, including {sorted(missing)[:5]}"
                )
        staged.rename(args.output)


if __name__ == "__main__":
    main()
