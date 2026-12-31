"""Replay seven-axis commands twice in the TurboRUA LIBERO simulator on CPU."""

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from .language_prompts import KEYS, packed
from .selection import canonical, excluded, load, number, vector

SUITES = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
PROBES = ("gap", "lift", "x", "y")
NEAR_CM = 0.5


class Reject(ValueError):
    """A simulation outcome which should be recorded and kept out of training."""


@lru_cache(maxsize=1)
def setup_mesa():
    """Set up one CPU simulator process. Call before importing MuJoCo or OpenGL."""
    work = Path(os.environ.get("WORK_DIR", Path(__file__).resolve().parents[2] / "runup-work"))
    repo = Path(os.environ.get("TURBORUA_ROOT", work / "repo")).resolve()
    if not (repo / "turborua/envs/libero/env.py").is_file():
        raise FileNotFoundError("Set TURBORUA_ROOT to a complete TurboRUA checkout")
    sys.path.insert(0, str(repo))
    os.environ.setdefault("LIBERO_PYTHON", sys.executable)
    os.environ.setdefault("LIBERO_MESA_DIR", str(work / "envs/mesa"))
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(work / "envs/libero/etc/libero"))
    os.environ.setdefault("USER", str(os.getuid()))
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    if not (Path(os.environ["LIBERO_MESA_DIR"]) / "share/glvnd/egl_vendor.d/50_mesa.json").is_file():
        raise FileNotFoundError("LIBERO_MESA_DIR must contain the Mesa EGL software renderer")
    if not Path(os.environ["LIBERO_CONFIG_PATH"]).is_dir():
        raise FileNotFoundError("Set LIBERO_CONFIG_PATH to the installed LIBERO config directory")
    from turborua.envs.libero.env import LiberoEnv, Milestones, MotionController

    (process,), _ = LiberoEnv.setup_env(SimpleNamespace(log_dir=Path.cwd()))
    os.environ.update(process.variables)
    os.environ["LP_NUM_THREADS"] = "1"
    return LiberoEnv, MotionController, Milestones


@contextmanager
def scene(suite, task_id, init):
    """Use the supplied reset instead of substituting an evaluation trial."""
    Env, Controller, Milestones = setup_mesa()
    import numpy as np

    env = Env(suite, task_id, 0)
    try:
        bddl = env._benchmark().get_task_bddl_file_path(task_id)
        with env._skip_setup_rendering():
            env.scene = env._scene_cls(
                bddl_file_name=str(bddl),
                camera_heights=512,
                camera_widths=512,
                hard_reset=False,
            )
            env.scene.seed(env.SEED)
            env.scene.reset()
            state = np.array(init, dtype=np.float64, copy=True)
            if (
                state.shape != (1 + env.scene.sim.model.nq + env.scene.sim.model.nv,)
                or not np.isfinite(state).all()
            ):
                raise Reject("reset dimension or values disagree with the task")
            env.scene.set_init_state(state)
            for _ in range(9):
                env.scene.step(env.STABILIZATION_ACTION.copy())
            env.milestones = Milestones(env.scene.env)
            obs, *_ = env.scene.step(env.STABILIZATION_ACTION.copy())
        yield env, Controller, obs
    finally:
        env._close_scene()


def _rgb(env):
    import numpy as np

    obs = env._render_observation()
    frames = tuple(
        np.ascontiguousarray(obs[env.OBSERVATION_KEY_BY_CAMERA[cam]][::-1, ::-1], dtype=np.uint8)
        for cam in ("agentview", "wrist")
    )
    if any(frame.shape != (512, 512, 3) or frame.std() <= 3 for frame in frames):
        raise Reject("invalid or nearly blank camera frame")
    return frames


def initial_views(suite, task_id, init):
    """Return two 512×512 RGB uint8 arrays in fixed-camera, wrist-camera order."""
    with scene(suite, task_id, init) as (env, _, _):
        return _rgb(env)


def positions(state):
    """Extract XYZ in metres from the pinned LIBERO flattened reset layout."""
    n, remainder = divmod(len(state) - 19, 13)
    if n < 2 or remainder not in (0, 2, 6, 8) or not all(math.isfinite(v) for v in state):
        raise ValueError("Unsupported LIBERO reset layout")
    result = []
    for i in range(n):
        start = 10 + 7 * i
        if abs(sum(float(v) ** 2 for v in state[start + 3 : start + 7]) - 1) > 1e-5:
            raise ValueError("Unexpected free-joint order or quaternion")
        result.append(tuple(float(v) for v in state[start : start + 3]))
    return tuple(result)


def distance_cm(a, b):
    if len(a) != len(b):
        raise ValueError("Incompatible object counts for one task")
    return 100 * max(math.dist(x, y) for x, y in zip(a, b))


@lru_cache(maxsize=40)
def official_positions(suite, task_id):
    """Use the official suite's 50 installed reset states, before stabilization."""
    Env, _, _ = setup_mesa()
    env = Env(suite, task_id, 0)
    # This compatibility hook only reads the pinned LIBERO installation.
    with env._permissive_torch_load():
        states = env._benchmark().get_task_init_states(task_id)
    if len(states) != 50:
        raise ValueError(f"Expected 50 official starts for {suite}/{task_id}")
    return tuple(positions(state.tolist() if hasattr(state, "tolist") else state) for state in states)


def validate(rows):
    """Reject malformed inputs before touching the simulator or creating output."""
    seen = {}
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"Record {line} needs a string id")
        sid = row["id"]
        if sid in seen:
            raise ValueError(f"Duplicate id {sid}")
        if row.get("src") not in ("TurboRUA", "SPAR", "PEAR"):
            raise ValueError(f"{sid}: invalid src")
        if "source_kind" in row and row["source_kind"] not in ("teacher", "expert"):
            raise ValueError(f"{sid}: use teacher or expert trajectories")
        if (
            not isinstance(row.get("suite"), str)
            or row["suite"] not in SUITES
            or type(row.get("task_id")) is not int
            or not 0 <= row["task_id"] < 10
        ):
            raise ValueError(f"{sid}: unknown suite or task_id")
        if "task" in row and (not isinstance(row["task"], str) or not row["task"].strip()):
            raise ValueError(f"{sid}: invalid task")
        if not isinstance(row.get("init"), list) or not all(number(v) for v in row["init"]):
            raise ValueError(f"{sid}: init must be a flat numerical array")
        positions(row["init"])
        actions, mask = row.get("actions"), row.get("supervised")
        if not isinstance(actions, list) or not actions or not all(vector(a) for a in actions):
            raise ValueError(f"{sid}: expected seven finite numbers per action")
        if (
            not isinstance(mask, list)
            or len(mask) != len(actions)
            or not all(type(x) is bool for x in mask)
        ):
            raise ValueError(f"{sid}: expected one boolean per action")
        if not all(type(row.get(k, False)) is bool for k in ("held_out", "overlap")):
            raise ValueError(f"{sid}: expected boolean exclusion flags")
        if "probes" in row:
            qs = row["probes"]
            if (
                not isinstance(qs, list)
                or len(qs) != len(actions)
                or any(not isinstance(q, list) or any(v not in PROBES for v in q) for q in qs)
            ):
                raise ValueError(f"{sid}: probes must be one list of probe names per action")
        if "fork_turn" in row:
            j = row["fork_turn"]
            if not row.get("reference_id") or type(j) is not int or not 1 <= j < len(actions):
                raise ValueError(f"{sid}: invalid fork_turn")
        if "observed_states" in row and (
            not isinstance(row["observed_states"], list)
            or len(row["observed_states"]) != len(actions) + 1
            or not all(vector(v) for v in row["observed_states"])
            or not isinstance(row.get("native_steps"), list)
            or len(row["native_steps"]) != len(actions)
            or not all(type(n) is int and n > 0 for n in row["native_steps"])
        ):
            raise ValueError(f"{sid}: malformed recorded states or native step counts")
        if "initial_rgb_pair_sha256" in row and not re.fullmatch(
            "[0-9a-f]{64}", str(row["initial_rgb_pair_sha256"])
        ):
            raise ValueError(f"{sid}: invalid initial camera checksum")
        if "executed_at_fork" in row and "intervention_actions" in row:
            raise ValueError(f"{sid}: choose either replacement or appended commands")
        for field in ("intervention_actions", "executed_at_fork"):
            if field not in row:
                continue
            extra = row[field]
            if (
                "fork_turn" not in row
                or not isinstance(extra, list)
                or not extra
                or not all(vector(a) for a in extra)
            ):
                raise ValueError(f"{sid}: {field} requires a fork_turn and seven-axis commands")
        seen[sid] = row
    if not seen:
        raise ValueError("Empty input")
    for sid, row in seen.items():
        ref = row.get("reference_id")
        if ref is not None:
            if (
                not isinstance(ref, str)
                or ref not in seen
                or seen[ref].get("reference_id")
                or any(row[k] != seen[ref][k] for k in ("suite", "task_id"))
            ):
                raise ValueError(f"{sid}: reference_id requires an ordinary trajectory of the same task")
    return list(seen.values())


def layout_groups(rows, results):
    """Connected components of same-task near resets and identical opening image pairs."""
    by_task = defaultdict(list)
    owner = {}
    for row in rows:
        key = row["suite"], row["task_id"]
        coords = positions(row["init"])
        fingerprint = hashlib.sha256(json.dumps((key, coords)).encode()).hexdigest()
        owner[row["id"]] = fingerprint
        by_task[key].append((row["id"], coords))
    parents = {v: v for v in owner.values()}

    def root(x):
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for items in by_task.values():
        for (left, a), (right, b) in itertools.combinations(items, 2):
            first = results[left].get("first")
            if (first and first == results[right].get("first")) or distance_cm(a, b) <= NEAR_CM + 1e-10:
                x, y = sorted((root(owner[left]), root(owner[right])))
                parents[y] = x
    return {sid: root(label) for sid, label in owner.items()}


def _state(controller, env, obs):
    value = controller.state(env.scene, obs)
    state = [float(value["arm"][name]) for name in KEYS] + [float(value["gripper"]["width"])]
    if not vector(state) or state[-1] < 0:
        raise Reject("invalid measured robot state")
    return state


def _objects(controller, env):
    """Measured placement targets in the robot base frame, in centimetres."""
    base, rotation = controller._base(env.scene)
    milestones = env.milestones
    result = {}
    for chain in milestones.chains:
        if chain.kind == "place":
            name = chain.predicate[1]
            pos = rotation.T @ (milestones._pos(name) - base) * 100
            xyz = [round(float(v), 3) for v in pos]
            if not vector(xyz, 3):
                raise Reject("invalid measured object position")
            result[name] = dict(xyz=xyz, held=bool(milestones._grasped(name)))
    return result


def _visible(env, target):
    """Count visible object pixels across both cameras, using the larger count."""
    import numpy as np

    sim = env.scene.sim
    model = sim.model
    ids = [
        i
        for i in range(model.ngeom)
        if (model.body_id2name(model.geom_bodyid[i]) or "").startswith(target + "_")
        or (model.geom_id2name(i) or "").startswith(target + "_")
    ]
    if not ids:
        raise Reject("target has no identifiable camera geometry")
    counts = []
    for camera in ("agentview", "robot0_eye_in_hand"):
        view = sim.render(width=512, height=512, camera_name=camera, segmentation=True)
        if isinstance(view, tuple):
            view = view[0]
        counts.append(int(np.isin(view[:, :, 1], ids).sum()))
    return max(counts)


def _png(frame, folder):
    """Address the PNG by its RGB payload. Concurrent writers publish complete files."""
    from PIL import Image

    digest = hashlib.sha256(frame.tobytes()).hexdigest()
    final = folder / (digest + ".png")
    if not final.exists():
        with tempfile.NamedTemporaryFile(dir=folder) as temporary:
            Image.fromarray(frame).save(temporary, format="PNG", compress_level=1)
            temporary.flush()
            try:
                os.link(temporary.name, final)
            except FileExistsError:
                pass
    return digest


def _task(env, source):
    raw = str(env._benchmark().get_task(env.task_id).language).strip()
    task = re.sub(r"\b(left|right)\b", lambda m: env.MIRRORED_SIDE_BY_SIDE[m[1]], raw)

    def normalize(text):
        return " ".join(text.casefold().split()).rstrip(".")

    if source and normalize(source) not in (normalize(task), normalize(raw)):
        raise Reject("task text disagrees with benchmark instruction")
    return task


def _probe_types(row, j):
    if "probes" in row:
        return row["probes"][j]
    x, y, z, _, _, _, width = row["actions"][j]
    eligible = (width < 0, z >= 3, abs(x) >= 1, abs(y) >= 1)
    return [name for name, active in zip(PROBES, eligible) if active]


def execution(row, j, action):
    """Return the precise command sequence sent to the controller at turn j."""
    if j + 1 != row.get("fork_turn"):
        return [action], False
    if "executed_at_fork" in row:
        return row["executed_at_fork"], True
    extra = row.get("intervention_actions", [])
    return [action, *extra], bool(extra)


def _measure(row, folder=None, probes=True, audit=None):
    """A fresh rollout. Record the exact motion trace independently of rendering."""
    trace, turns, first = [], [], None
    task_id, suite = row["task_id"], row["suite"]
    with scene(suite, task_id, row["init"]) as (env, ctrl, obs):
        task = _task(env, row.get("task"))
        budget = env.MAX_STEP_N_BY_SUITE[suite]
        predicates = env.scene.env.parsed_problem["goal_state"]
        if not predicates:
            raise Reject("task has no goal predicates")
        n = 0
        for j, (action, supervised) in enumerate(zip(row["actions"], row["supervised"])):
            state = _state(ctrl, env, obs)
            objects = _objects(ctrl, env)
            commands, injected = execution(row, j, action)
            media = {}
            if folder is not None or j == 0:
                frames = _rgb(env)
                if j == 0:
                    first = [hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames]
                    if audit is not None:
                        audit.setdefault("first", first)
                    expected = row.get("initial_rgb_pair_sha256")
                    if expected and hashlib.sha256("".join(first).encode()).hexdigest() != expected:
                        raise Reject("initial camera pair differs from teacher record")
                if folder is not None:
                    media["images"] = [_png(frame, folder) for frame in frames]
                    if audit is not None:
                        audit.setdefault("seen", set()).update(media["images"])
                    if probes and len(objects) == 1 and not injected and supervised:
                        kinds = _probe_types(row, j)
                        if kinds:
                            media["visible_pixels"] = _visible(env, next(iter(objects)))
                            media["probes"] = kinds
            moves_hash = hashlib.sha256()
            previous_n = n
            outcomes = []
            for command in commands:
                with env._no_render():
                    obs, moves, rewards, stop, reason = ctrl(
                        env.scene, obs, packed(canonical(command))
                    ).move(budget - n)
                if not 0 < len(moves) <= budget - n:
                    raise Reject("controller violated native step budget")
                n += len(moves)
                moves_hash.update(
                    json.dumps([moves, rewards], allow_nan=False, separators=(",", ":")).encode()
                )
                outcomes.append(reason)
                if stop or n == budget:
                    break
            win = bool(env.scene.env._check_success())
            goals = [bool(env.milestones._native(tuple(g))) for g in predicates]
            after = _state(ctrl, env, obs)
            if "observed_states" in row:
                if (
                    row["observed_states"][j : j + 2] != [state, after]
                    or n - previous_n != row["native_steps"][j]
                ):
                    raise Reject(f"teacher transition differs at turn {j + 1}")
                if (stop or n == budget) and j + 1 != len(row["actions"]):
                    raise Reject("teacher replay terminated early")
            obj_after = _objects(ctrl, env)
            turn = dict(
                state=state,
                action=action,
                after=after,
                objects=objects,
                objects_after=obj_after,
                supervised=supervised and not injected,
                progress=sum(goals) / len(goals),
                timeout="timeout" in outcomes or n == budget,
                native_end=n,
                outcomes=outcomes,
                goals=goals,
            )
            if injected:
                if len(outcomes) != len(commands):
                    raise Reject("episode ended before intervention completed")
                turn["intervention_actions"] = row.get("intervention_actions", commands)
                if "executed_at_fork" in row:
                    turn["replaced_action"] = True
            trace.append((turn, moves_hash.hexdigest(), bool(stop), win))
            turns.append({**turn, **media})
            if stop or n == budget:
                break
        if not (stop and win and all(goals)):
            raise Reject("did not reach every native goal")
        if not any(turn["supervised"] for turn in turns):
            raise Reject("no supervised action before termination")
        return dict(task=task, first=first, trace=trace, turns=turns)


def _replay(job):
    row, folder, probes = job
    sid = row["id"]
    coords = positions(row["init"])
    refs = official_positions(row["suite"], row["task_id"])
    distance = min(distance_cm(coords, ref) for ref in refs)
    result = dict(id=sid, min_eval_distance_cm=distance)
    try:
        a = _measure(row, audit=result)
        result["first"] = a["first"]
        b = _measure(row, folder, probes, audit=result)
        if any(a[k] != b[k] for k in ("task", "first", "trace")):
            raise Reject("second pass diverged")
        result.update(task=b["task"], turns=b["turns"])
        result.pop("seen", None)
    except Reject as error:
        result["reason"] = str(error)
    return result


def _fork(row, results, groups):
    ref = row["reference_id"]
    if not results[ref].get("turns") or groups[ref] != groups[row["id"]]:
        raise Reject("no verified reference in this layout")
    a, b = results[ref]["turns"], results[row["id"]]["turns"]
    for i, (left, right) in enumerate(zip(a, b)):
        if left["images"] != right["images"]:
            if not i or row.get("fork_turn", i) != i:
                break
            return i
        if left["state"] != right["state"] or left["action"] != right["action"]:
            break
    raise Reject("no observable fork after a shared prefix")


def _publish(rows, results, folder, output, exclude):
    """Propagate exclusions across the component before publishing any images."""
    groups = layout_groups(rows, results)
    blocked = defaultdict(set)
    for row in rows:
        result, group = results[row["id"]], groups[row["id"]]
        if row.get("held_out") or row.get("overlap"):
            blocked[group].add("marked held out")
        if result["min_eval_distance_cm"] <= NEAR_CM + 1e-10:
            blocked[group].add("near official start")
        if (
            exclude.intersection(result.get("first", []))
            or exclude.intersection(result.get("seen", ()))
            or any(exclude.intersection(turn["images"]) for turn in result.get("turns", []))
        ):
            blocked[group].add("held-out image")
    rejected = Counter()
    actions = verified = 0
    images = output / "images"
    images.mkdir()
    with (
        (output / "rejected.jsonl").open("x", encoding="utf8") as rejected_file,
        (output / "replays.jsonl.part").open("x", encoding="utf8") as accepted,
    ):
        for row in rows:
            sid = row["id"]
            result, group = results[sid], groups[sid]
            reasons = sorted(blocked.get(group, ()))
            fork = {}
            if result.get("reason"):
                reasons.append(result["reason"])
            elif row.get("reference_id"):
                try:
                    fork = dict(
                        reference_id=row["reference_id"],
                        fork_turn=_fork(row, results, groups),
                    )
                except Reject as error:
                    reasons.append(str(error))
            if reasons:
                rejected.update(reasons)
                rejected_file.write(json.dumps(dict(id=sid, group=group, reasons=reasons)) + "\n")
                continue
            item = {k: row[k] for k in ("id", "src", "suite", "task_id", "source_kind") if k in row}
            item.update(
                task=result["task"],
                group=group,
                success=True,
                validated=True,
                min_eval_distance_cm=result["min_eval_distance_cm"],
                turns=result["turns"],
                **fork,
            )
            for turn in item["turns"]:
                for digest in turn["images"]:
                    name = digest + ".png"
                    if not (images / name).exists():
                        (folder / name).replace(images / name)
                actions += int(turn["supervised"])
            verified += 1
            accepted.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
    (output / "replays.jsonl.part").rename(output / "replays.jsonl")
    summary = dict(
        inputs=len(rows),
        position_filter={
            "coordinates": "reset_before_stabilization",
            "max_distance_cm": NEAR_CM,
            "references_per_task": 50,
            "matched_inputs": sum(r["min_eval_distance_cm"] <= NEAR_CM + 1e-10 for r in results.values()),
            "excluded_groups": sum("near official start" in reasons for reasons in blocked.values()),
        },
        groups=len(set(groups.values())),
        blocked_groups=len(blocked),
        accepted=verified,
        supervised_actions=actions,
        rejected=len(rows) - verified,
        reason_counts=dict(rejected),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    return summary


def run(source, output, workers=1, exclude_images=None, probes=True):
    if workers < 1:
        raise ValueError("--workers must be positive")
    rows = validate(load(source))
    exclude = excluded(exclude_images)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        folder = Path(temp)
        jobs = [(row, folder, probes) for row in rows]
        if workers == 1:
            results = {r["id"]: r for r in map(_replay, jobs)}
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                results = {r["id"]: r for r in pool.map(_replay, jobs)}
        return _publish(rows, results, folder, output, exclude)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL with LIBERO resets and action vectors",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for replays.jsonl and images/",
    )
    parser.add_argument("--workers", type=int, default=1, help="Independent CPU processes (default 1)")
    parser.add_argument("--exclude-images", type=Path, help="Held-out RGB SHA-256 digests, one per line")
    parser.add_argument(
        "--no-probes",
        action="store_true",
        help="Skip single-object visibility masks for SFT-only runs",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate the input without simulation or file writes",
    )
    args = parser.parse_args()
    try:
        if args.check_only:
            rows = validate(load(args.input))
            summary = dict(
                inputs=len(rows),
                actions=sum(len(r["actions"]) for r in rows),
                excluded_images=len(excluded(args.exclude_images)),
                check_only=True,
            )
        else:
            summary = run(
                args.input,
                args.output,
                args.workers,
                args.exclude_images,
                not args.no_probes,
            )
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
    if not args.check_only and not summary["accepted"]:
        raise SystemExit("No eligible replay. Inspect rejected.jsonl.")


if __name__ == "__main__":
    main()
