"""Offline tests with programmatically drawn scenes and synthetic dialogue seeds."""

import copy
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from fixtures.visual_fixture import make

from data_process import language, sft, visual
from data_process.selection import eligible, load, save, system_prompt


def command(message):
    return json.loads(message["content"].splitlines()[1])


class LanguageTest(unittest.TestCase):
    def test_fresh_balanced_commands(self):
        rows = list(language.generate(seed=5))
        self.assertEqual(len(rows), 32 * 7)
        self.assertEqual(len(set(r["id"] for r in rows)), len(rows))
        self.assertEqual(
            Counter(k for r in rows for k in r["types"]),
            dict(explicit=842, correction=352, grasp=342, target=336, memory=176),
        )
        for step in range(1, 33):
            batch = [r for r in rows if r["step"] == step]
            self.assertEqual([x["n"] for x in batch], [4, 4, 4, 4, 12, 12, 24])
            widths = Counter(
                command(m)["gripper"]["width"]
                for r in batch
                for m in r["messages"][2::2]
            )
            self.assertEqual(widths[-1], widths[1])
            self.assertEqual(widths[1], 5 if step % 2 else 6)
        self.assertEqual(rows[:7], list(language.generate(1, 5)))
        self.assertNotEqual(
            rows[0]["messages"], next(language.generate(1, 6))["messages"]
        )

    def test_named_waypoints(self):
        import re

        updates = 0
        # This seed previously exhausted all 26 names on a 24-turn dialogue.
        rows = list(language.generate(32, seed=20261204))
        self.assertEqual(sum(row["n"] for row in rows), 2048)
        for row in rows:
            points = {}
            for kind, user, assistant in zip(
                row["types"], row["messages"][1::2], row["messages"][2::2]
            ):
                measured, task = user["content"].split("\n\n", 1)
                for name, values in re.findall(
                    r"waypoint ([A-Z]) (?:at|to) (\[[^]]+\]) cm\.", task
                ):
                    points[name] = json.loads(values)
                if kind == "memory":
                    name = re.search(r"saved waypoint ([A-Z])\.", task)[1]
                    arm = json.loads(measured)["arm"]
                    move = command(assistant)["arm"]
                    self.assertEqual(
                        points[name], [round(arm[k] + move[k], 1) for k in "xyz"]
                    )
                    updates += 1
        self.assertGreater(updates, 0)


class SelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.pool = make(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_streams(self):
        with TemporaryDirectory() as root:
            for kind, api in [("visual", visual), ("sft", sft)]:
                path = Path(root) / (kind + ".jsonl")
                save(path, api.select(self.pool))
                rows = list(load(path))
                self.assertEqual(rows, list(api.select(self.pool)))
                self.assertEqual(len(rows), len({r["id"] for r in rows}))
                for r in rows:
                    self.assertEqual(r["part"], kind)
                    self.assertEqual(r["n"], len(r["loss_message_indices"]))
                    for m in r["messages"][1::2]:
                        images = [
                            b["path"] for b in m["content"] if b["type"] == "image"
                        ]
                        self.assertTrue(images)
                        self.assertTrue(all((self.root / p).is_file() for p in images))
                with self.assertRaises(FileExistsError):
                    save(path, api.select(self.pool))

    def test_rgb_hashes(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        for p in (self.root / "images").glob("*.png"):
            with Image.open(p) as image:
                self.assertEqual(image.size, (512, 512))
                self.assertEqual(
                    hashlib.sha256(image.convert("RGB").tobytes()).hexdigest(), p.stem
                )

    def test_prompt_and_recovery(self):
        events = list(sft.recoveries(self.pool[1]["turns"]))
        self.assertEqual(events, [sft.Recovery(2, 3, 5, 6, "block", "miss")])
        docs = list(sft.select(self.pool))
        primary = [r for r in docs if r["kind"] == "main"]
        self.assertEqual(sum(0 in r["turns"] for r in primary), 1)
        self.assertEqual(len(primary), 2)
        detour = next(r for r in primary if r["sid"] == "detour")
        self.assertNotIn(2, detour["turns"])
        self.assertNotIn(6, detour["loss_message_indices"])
        self.assertEqual(command(detour["messages"][6])["gripper"]["width"], -8)
        self.assertEqual(detour["corrections"], [3, 4, 5, 6])
        self.assertEqual(
            detour["messages"][0]["content"], system_prompt(self.pool[1]["task"])
        )
        self.assertIn("## ENVIRONMENT", detour["messages"][0]["content"])
        for review in (r for r in docs if r["kind"] == "bonus"):
            self.assertTrue(set(review["turns"]) <= set(detour["turns"]))
            self.assertGreater(review["phase"], detour["phase"])
        self.assertEqual(sum(r["n"] for r in sft.select(self.pool, answers=13)), 13)
        with self.assertRaises(ValueError):
            list(sft.select(self.pool, answers=2))
        # If the retry never raised the object, the failed close cannot be verified.
        turns = copy.deepcopy(self.pool[1]["turns"])
        turns[-1]["objects_after"]["block"]["xyz"] = [45, 0, 8]
        self.assertFalse(list(sft.recoveries(turns)))

    def test_visual_comparisons(self):
        docs = list(visual.select(self.pool))
        self.assertEqual(set(d["kind"] for d in docs), set(visual.TARGETS[0]))
        feedback = [r for r in docs if r["kind"] == "feedback"]
        self.assertEqual(len(feedback), 2)
        self.assertEqual(len({r["unit_id"] for r in feedback}), 1)
        probes = [r for r in docs if r["kind"] == "forward"]
        self.assertEqual(
            {r["messages"][-1]["content"] for r in probes}, {"above", "below"}
        )
        self.assertEqual(len({r["contrast"] for r in probes}), 1)
        self.assertEqual(
            probes[0]["messages"][1]["content"][0],
            probes[1]["messages"][1]["content"][0],
        )
        self.assertTrue(
            any(
                json.loads(d["messages"][-1]["content"])["x"] == 2
                for d in docs
                if d["kind"] == "inverse"
            )
        )
        with self.assertRaises(ValueError):
            list(visual.select(self.pool, strict=True))

    def test_exclusions_and_schema(self):
        rows = copy.deepcopy(self.pool)
        self.assertFalse(
            eligible(rows, exclude_images={rows[1]["turns"][1]["images"][0]})
        )
        rows[0]["min_eval_distance_cm"] = 0.5
        self.assertFalse(eligible(rows))
        rows[0]["turns"][0]["action"][0] = float("nan")
        with self.assertRaises(ValueError):
            eligible(rows)
        with self.assertRaises(ValueError):
            eligible(self.pool * 2)

    def test_replay_labels(self):
        rows = copy.deepcopy(self.pool)
        for row in rows:
            row.update(src="PEAR", suite="libero_10", source_kind="teacher")
        self.assertEqual({r["suite"] for r in sft.select(rows)}, {"Long"})
        rows[0]["source_kind"] = "student"
        with self.assertRaises(ValueError):
            list(sft.select(rows))

    def test_overlapping_context(self):
        turns = list(range(51))
        left, right = sft.windows(turns, tokens=35000)
        self.assertEqual(left, (0, 40, turns[:40]))
        self.assertEqual(right, (7, 51, turns[40:]))
        self.assertEqual(list(sft.windows(turns, tokens=30000)), [(0, 51, turns)])


if __name__ == "__main__":
    unittest.main()
