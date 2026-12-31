"""CPU rendering for fixed histories and live demos, using LIBERO's own interpreter."""

import hashlib
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .latency import DRAWER, REFERENCE, check, sample
from .protocol import CONFIG, PANELS, ROOT, panel, read, sha
from .runtime import save


def _setup():
    from data_process.replay import setup_mesa

    env, controller, _ = setup_mesa()
    check(tuple(env.CAMERAS) == ("agentview", "wrist"), "Wrong camera ordering")
    check(env.SEED == CONFIG["simulator_seed"], "Wrong simulator seed")
    return env, controller


def _images(env, observation):
    import numpy as np

    for camera in env.CAMERAS:
        rgb = np.ascontiguousarray(
            observation[env.OBSERVATION_KEY_BY_CAMERA[camera]][::-1, ::-1], dtype=np.uint8
        )
        check(rgb.shape == (512, 512, 3) and rgb.std() > 0, "Invalid camera observation")
        yield rgb


def _source(args):
    """Regenerate native commands from published EEF actions and check every MuJoCo state."""
    import numpy as np
    from PIL import Image

    archive, dest, start = args
    slug = start["sample"]
    folder = dest / slug
    folder.mkdir()
    trace = read(archive / "traces" / (slug + ".json"))
    with np.load(archive / "states" / (slug + ".npz"), allow_pickle=False) as z:
        states, pos, quat = (z[k] for k in ("states", "body_pos", "body_quat"))
    env_class, controller = _setup()
    env = env_class(*panel(PANELS / "libero_all.json")[start["index"]])
    rows = []
    cursor = 0
    try:
        obs = env._open_scene(render_initial=True)
        sim = env.scene.sim
        check(
            np.array_equal(sim.get_state().flatten(), states[0])
            and np.array_equal(sim.model.body_pos, pos)
            and np.array_equal(sim.model.body_quat, quat),
            f"Incorrect initial state for {slug}",
        )
        step = env.scene.step

        def checked_step(control):
            nonlocal cursor
            result = step(np.asarray(control, dtype=np.float64).copy())
            cursor += 1
            check(
                cursor < len(states) and np.array_equal(sim.get_state().flatten(), states[cursor]),
                f"Physics drift for {slug}, native step {cursor}",
            )
            return result

        env.scene.step = checked_step
        reply = dict(actions=[], rewards=[], executed=0, outcome=None, done=False)
        for j, turn in enumerate(trace["turns"]):
            check(not reply["done"], f"Premature termination for {slug}")
            text = turn["input"][-3]["text"]
            state = controller.state(env.scene, obs)
            check(json.loads(text.split("\n\n")[0]) == state, f"State mismatch for {slug}, turn {j + 1}")
            progress = env.milestones.progress()
            obs_images = env._render_observation() if j else obs
            digests = []
            for camera, rgb in enumerate(_images(env, obs_images)):
                Image.fromarray(rgb).save(folder / f"{j}-{camera}.png", compress_level=1)
                digests.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            rows.append(
                dict(
                    result=dict(
                        **reply,
                        state=state,
                        instruction=trace["instruction"],
                        continued=False,
                        progress=progress,
                    ),
                    rgb=digests,
                    input=text,
                    output=turn["output"] + "<|im_end|>",
                )
            )
            (call,) = turn["calls"]
            before = cursor
            with env._no_render():
                obs, actions, rewards, done, outcome = controller(env.scene, obs, call["args"]).move(
                    env.MAX_STEP_N_BY_SUITE[env.suite] - before
                )
            reply = dict(
                actions=actions, rewards=rewards, executed=len(actions), outcome=outcome, done=bool(done)
            )
            expected = dict(
                executed=len(actions),
                outcome=outcome,
                done=bool(done),
                state=controller.state(env.scene, obs),
                success=bool(done and sum(rewards) > 0),
            )
            check(
                call["steps"] == [before, cursor] and call["result"] == expected,
                f"Controller drift for {slug}, turn {j + 1}",
            )
        check(cursor + 1 == len(states), f"Incomplete replay of {slug}")
    finally:
        env._close_scene()
    path = folder / "history.json"
    save(path, dict(turns=rows, sample=slug))
    return slug, sha(path)


def prepare(archive, dest, starts):
    workers = int(os.environ.get("REPLAY_WORKERS", "4"))
    check(1 <= workers <= 80, "Choose 1–80 CPU workers")
    dest.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        manifests = dict(pool.map(_source, [(archive, dest, s) for s in starts]))
    save(dest / "manifest.json", dict(reference=sha(REFERENCE), histories=manifests))


def timeline(turns):
    """Snap cumulative wait time to the 20 Hz grid. Keep every native motion frame."""
    frames = [0]
    clock = 0.0
    for turn in turns:
        wait = turn["decision_ms"] / 1000
        n = turn["executed"]
        check(
            math.isfinite(wait) and wait >= 0 and type(n) is int and n >= 0,
            "Invalid timing or step count",
        )
        check(turn["steps_before"] == frames[-1], "Missing or duplicated native steps")
        clock += wait
        frames += [frames[-1]] * (round(clock * 20) - len(frames) + 1)
        frames += list(range(frames[-1] + 1, frames[-1] + 1 + n))
        clock += n / 20
    return frames


def encode(folder, indices, target):
    check(not target.exists(), f"Output exists: {target}")
    for j, k in enumerate(indices):
        (folder / f"frame-{j:05}.png").symlink_to(f"raw-{k:05}.png")
    dest = folder / "demo.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            "20",
            "-i",
            str(folder / "frame-%05d.png"),
            "-vf",
            "tpad=stop_mode=clone:stop_duration=0.9",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )
    dest.rename(target)


def render(run):
    import numpy as np
    from PIL import Image

    case = run / "live"
    result = read(case / "result.json")
    native = read(case / "native.json")
    rows = list(map(json.loads, (case / "actions.jsonl").read_bytes().splitlines()))
    decisions = result["decisions"]
    env_key = panel(PANELS / "libero_all.json")[DRAWER]
    check(
        native["env"] == dict(zip(("suite", "task_id", "trial_id"), env_key))
        and result["index"] == DRAWER,
        "Unexpected drawer start",
    )
    digest = read(ROOT / "dataset/model_manifest.json")["model.safetensors"]
    check(
        result["model_sha"] == digest
        and not result["thinking_tokens"]
        and not result["thinking"]
        and result["temperature"] == 0
        and native["success"] == result["success"],
        "Invalid demo profile",
    )
    check(all(r["uid"] == result["uid"] for r in [native, *rows]), "Mixed episode logs")
    check(
        len(rows) == len(decisions) + 1 and len(decisions) == result["turns"] > 0,
        "Each decision must produce one executed action to render",
    )
    check(len(native["actions"]) == result["native_steps"], "Unexpected native action count")
    env_class, controller = _setup()
    env = env_class(**native["env"])
    turns = []
    cursor = 0
    with TemporaryDirectory(dir=run) as tmp:
        from pathlib import Path

        folder = Path(tmp)

        def capture(ob):
            rgb = list(_images(env, ob))
            Image.fromarray(np.hstack(rgb)).save(folder / f"raw-{cursor:05}.png", compress_level=1)

        try:
            obs = env._open_scene(render_initial=True)
            check(
                env.scene.env.control_freq == 20
                and controller.state(env.scene, obs) == rows[0]["state"],
                "Unexpected demo initial state or control frequency",
            )
            capture(obs)
            for j, (row, d) in enumerate(zip(rows[1:], decisions, strict=True), 1):
                check(
                    row["steps_before"] == cursor and d["turn"] == j and d["action"] == row["action"],
                    f"Action mismatch at turn {j}",
                )
                for _ in range(row["executed"]):
                    obs = env._step(np.asarray(native["actions"][cursor]))
                    cursor += 1
                    capture(env._render_observation())
                check(
                    row["state"] == controller.state(env.scene, obs)
                    and row["success"] == bool(env.scene.env._check_success()),
                    f"Replay drift at turn {j}",
                )
                turns.append(
                    {
                        **d,
                        **{
                            k: row[k]
                            for k in ("executed", "steps_before", "state", "success", "outcome")
                        },
                    }
                )
            check(
                result["success"] == turns[-1]["success"] and cursor == result["native_steps"],
                "Replay differs from live episode",
            )
        finally:
            env._close_scene()
        indices = timeline(turns)
        encode(folder, indices, run / "demo.mp4")
    info = dict(
        sample=sample(env_key),
        hz=20,
        success=result["success"],
        native_steps=cursor,
        policy_seconds=sum(d["decision_ms"] for d in decisions) / 1000,
        live_loop_seconds=result["seconds"],
        video_frames=len(indices) + 18,
    )
    save(
        run / "timeline.json",
        dict(**info, native_frame_indices=indices, final_hold_frames=18, turns=turns),
    )
    return info
