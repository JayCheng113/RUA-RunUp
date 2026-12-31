"""CPU fixtures for replay checks. No LIBERO installation, downloads or simulator jobs."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from data_process import replay
from data_process.language_prompts import packed
from data_process.selection import eligible, load


def reset(x):
    data = [0.0] * 45
    data[10], data[13], data[20] = x, 1.0, 1.0
    return data


def example(sid="ordinary", x=0.0):
    return dict(
        id=sid,
        src="TurboRUA",
        source_kind="teacher",
        suite="libero_10",
        task_id=0,
        init=reset(x),
        actions=[[2, 0, 0, 0, 0, 0, -1], [0, 0, 4, 0, 0, 0, 0]],
        supervised=[True, True],
    )


class ReplaySchema(unittest.TestCase):
    def test_reject_invalid_inputs(self):
        row = example()
        for changes in (
            {"source_kind": "student"},
            {"init": [0] * 45},
            {"task_id": True},
            {"actions": [[0] * 6]},
            {"supervised": [1, 1]},
            {"actions": [[float("nan")] * 7, [0] * 7]},
            {"reference_id": "missing"},
        ):
            with self.assertRaises(ValueError):
                replay.validate([{**row, **changes}])
        with self.assertRaises(ValueError):
            replay.validate([row, row])

    def test_check_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            source = path / "input.jsonl"
            source.write_text(json.dumps(example()) + "\n")
            stdout = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "data_process.replay",
                    "--input",
                    str(source),
                    "--output",
                    str(path / "out"),
                    "--check-only",
                ],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
            )
            self.assertEqual(json.loads(stdout)["actions"], 2)
            self.assertFalse((path / "out").exists())

    def test_transitive_same_task_grouping(self):
        rows = [example(str(i), x) for i, x in enumerate([0, 0.004, 0.008, 0.3, 0.3])]
        rows[1]["src"] = "SPAR"
        rows[-1]["task_id"] = 1
        results = {r["id"]: {} for r in rows}
        groups = replay.layout_groups(rows, results)
        self.assertEqual(groups["0"], groups["2"])
        self.assertNotEqual(groups["2"], groups["3"])
        self.assertNotEqual(groups["3"], groups["4"])
        for i in ("2", "3"):
            results[i]["first"] = ["fixed", "wrist"]
        self.assertEqual(
            len(set(replay.layout_groups(rows[::-1], results).values())), 2
        )
        self.assertAlmostEqual(
            replay.distance_cm(
                replay.positions(reset(0.001)), replay.positions(reset(0.006))
            ),
            0.5,
        )

    def test_reset_filter_includes_five_mm_before_stabilization(self):
        # Identical post-reset observations do not change the pre-physics XYZ measurement.
        settled = dict(task="demo", first=["fixed", "wrist"], trace=[1], turns=[])
        rows = [dict(example(str(i), x), task_id=i) for i, x in enumerate((0.005, 0.005001))]
        with (
            patch.object(replay, "official_positions", return_value=[replay.positions(reset(0))] * 50),
            patch.object(replay, "_measure", return_value=settled),
        ):
            results = {r["id"]: replay._replay((r, None, False)) for r in rows}
        with tempfile.TemporaryDirectory() as tmp:
            summary = replay._publish(rows, results, None, Path(tmp), set())
            self.assertEqual(summary["position_filter"]["matched_inputs"], 1)
            self.assertEqual(summary["position_filter"]["excluded_groups"], 1)
            self.assertEqual(summary["reason_counts"], {"near official start": 1})
            self.assertEqual([row["id"] for row in load(Path(tmp) / "replays.jsonl")], ["1"])

    def test_trace_disagreements_and_failure(self):
        first = dict(task="demo", first=["a", "b"], trace=[1], turns=[])
        second = dict(first, trace=[2])
        with (
            patch.object(
                replay,
                "official_positions",
                return_value=[replay.positions(reset(0.1))] * 50,
            ),
            patch.object(
                replay,
                "_measure",
                side_effect=[first, second, replay.Reject("goal failed")],
            ),
        ):
            self.assertEqual(
                replay._replay((example(), None, False))["reason"],
                "second pass diverged",
            )
            self.assertEqual(
                replay._replay((example(), None, False))["reason"], "goal failed"
            )

    def test_near_official_and_image_exclusion_propagate(self):
        rows = [
            example(str(i), x) for i, x in enumerate([0.003, 0.007, 0.4, 0.401, 0.6])
        ]
        rows[1]["src"] = "SPAR"
        rows[4]["held_out"] = True
        results = {
            r["id"]: dict(
                min_eval_distance_cm=100 * r["init"][10],
                turns=[dict(images=[r["id"] * 64, "f" * 64])],
            )
            for r in rows
        }
        results["4"]["reason"] = "incomplete"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            summary = replay._publish(rows, results, None, path, {"2" * 64})
            self.assertEqual(summary["blocked_groups"], 3)
            self.assertEqual(summary["accepted"], 0)
            self.assertEqual(summary["reason_counts"]["held-out image"], 2)
            self.assertEqual(summary["reason_counts"]["near official start"], 2)
            self.assertEqual(len(list(load(path / "rejected.jsonl"))), 5)

    def test_branch_requires_shared_prefix(self):
        common = dict(state=[0] * 7, action=[1] * 7, images=["a", "b"])
        row = dict(id="branch", reference_id="ordinary", fork_turn=1)
        results = {
            "ordinary": dict(turns=[common, dict(common, images=["c", "d"])]),
            "branch": dict(turns=[common, dict(common, images=["x", "y"])]),
        }
        groups = dict(ordinary="same", branch="same")
        self.assertEqual(replay._fork(row, results, groups), 1)
        results["branch"]["turns"][0] = dict(common, action=[0] * 7)
        with self.assertRaises(replay.Reject):
            replay._fork(row, results, groups)


@unittest.skipUnless(
    importlib.util.find_spec("numpy") and importlib.util.find_spec("PIL"),
    "NumPy and Pillow",
)
class FakeControllerReplay(unittest.TestCase):
    """Exercise reset, observation orientation, exact trace, visibility and publication."""

    def test_two_pass_replay(self):
        import numpy as np
        from PIL import Image

        events = []

        class Scene:
            def __init__(self, **kwargs):
                self.sim = SimpleNamespace(model=SimpleNamespace(nq=23, nv=21))
                self.env = self
                self.done = False
                self.steps = 0
                self.parsed_problem = dict(goal_state=[("On", "block", "bin")])
                self.obs = [40, 4, 18, 3.1, 0, 0, 8.0]

            def _check_success(self):
                return self.done

            def seed(self, seed):
                events.append(("seed", seed))

            def reset(self):
                events.append("reset")

            def set_init_state(self, data):
                events.append(("init", data.tolist()))

            def step(self, a):
                self.steps += 1
                events.append(self.steps)
                return self.obs, 0, False, {}

        class Env:
            SEED = 7
            STABILIZATION_ACTION = [0] * 6 + [-1]
            MIRRORED_SIDE_BY_SIDE = {"left": "right"}
            MAX_STEP_N_BY_SUITE = {"libero_10": 520}
            OBSERVATION_KEY_BY_CAMERA = {"agentview": "a", "wrist": "w"}
            _scene_cls = Scene

            def __init__(self, s, t, i):
                self.task_id = t

            def _benchmark(self):
                return SimpleNamespace(
                    get_task_bddl_file_path=lambda _: "test",
                    get_task=lambda _: SimpleNamespace(language="move left"),
                )

            def _close_scene(self):
                events.append("close")

            def _no_render(self):
                return nullcontext()

            _skip_setup_rendering = _no_render

            def _render_observation(self):
                image = np.zeros((512, 512, 3), dtype=np.uint8)
                image[:256, :, 1] = int(self.scene.obs[0])
                return {"a": image, "w": image + 20}

        class Milestones:
            def __init__(self, env):
                self.env = env
                self.chains = [
                    SimpleNamespace(kind="place", predicate=("On", "block", "bin"))
                ]
                events.append(("milestones", env.steps))

            def _native(self, key):
                return self.env.done

            def _pos(self, obj):
                return np.array([0.42, 0.04, 0.02 if self.env.done else -0.02])

            def _grasped(self, obj):
                return self.env.obs[-1] < 4

        class Controller:
            def __init__(self, scene, obs, command):
                self.scene = scene
                self.command = command

            @staticmethod
            def state(scene, obs):
                return packed(obs)

            @staticmethod
            def _base(scene):
                return np.array([0.1, 0, -0.05]), np.eye(3)

            def move(self, budget):
                self.scene.obs[0] += self.command["arm"]["x"]
                self.scene.obs[6] = 2
                self.scene.done = self.command["arm"]["z"] > 0
                return (
                    self.scene.obs,
                    [[0] * 7],
                    [0],
                    self.scene.done,
                    "done" if self.scene.done else "reached",
                )

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                replay, "setup_mesa", return_value=(Env, Controller, Milestones)
            ),
            patch.object(
                replay,
                "official_positions",
                return_value=[replay.positions(reset(0.2))] * 50,
            ),
            patch.object(replay, "_visible", return_value=70),
        ):
            fixed, wrist = replay.initial_views("libero_10", 0, reset(0))
            self.assertEqual(tuple(fixed[0, 0]), (0, 0, 0))
            self.assertEqual(tuple(wrist[-1, -1]), (20, 60, 20))
            self.assertEqual(
                events,
                [
                    ("seed", 7),
                    "reset",
                    ("init", reset(0)),
                    *range(1, 10),
                    ("milestones", 9),
                    10,
                    "close",
                ],
            )
            source, out = Path(d) / "input.jsonl", Path(d) / "out"
            source.write_text(json.dumps(example()) + "\n")
            summary = replay.run(source, out)
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(summary["blocked_groups"], 0)
            self.assertEqual(events.count("close"), 3)
            [record] = eligible(load(out / "replays.jsonl"))
            self.assertEqual(record["task"], "move right")
            first, second = record["turns"]
            self.assertEqual(first["action"], example()["actions"][0])
            self.assertEqual(first["objects"]["block"]["xyz"], [32, 4, 3])
            self.assertTrue(second["objects"]["block"]["held"])
            self.assertEqual(second["visible_pixels"], 70)
            self.assertEqual(second["probes"], ["lift"])
            for digest in first["images"] + second["images"]:
                with Image.open(out / "images" / (digest + ".png")) as img:
                    self.assertEqual(img.size, (512, 512))
                    self.assertEqual(
                        hashlib.sha256(img.convert("RGB").tobytes()).hexdigest(), digest
                    )
            with self.assertRaises(FileExistsError):
                replay.run(source, out)


if __name__ == "__main__":
    unittest.main()
