"""CPU regression tests. All source rows, token IDs and pixels here are synthetic."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from data_process.evaluation_exclusions import write_hashes
from data_process.language_prompts import packed
from data_process.plan import make_plan, pack, rate
from data_process.prepare import stage_image
from data_process.sources import dialogue, media, turbo_kind, vector
from data_process.tokenize import validate


def raw():
    x = packed([41, 3, 23, 0, 0, 0, 8])
    obs = dict(
        role="user",
        content=[
            dict(type="text", text=json.dumps(x) + "\nObservation"),
            dict(type="text", text="[agentview]"),
            dict(type="image", image_index=0),
            dict(type="text", text="[wrist]"),
            dict(type="image", image_index=1),
        ],
    )
    cmd = dict(
        role="assistant",
        content="```json\n" + json.dumps(packed([0, 0, 1, 0, 0, 0, 0])) + "\n```",
        reasoning_content="A synthetic explanation.",
    )
    return dict(
        messages=[
            dict(role="system", content="Protocol\n## TASK\nRaise the arm."),
            obs,
            cmd,
            obs,
            cmd,
        ],
        masked_turns=[0],
    )


def document(i, n=1, phase=1, part="sft", key=None):
    return dict(
        id=str(i),
        group=str(i),
        unit_id=key or str(i),
        tokens=100,
        images=2,
        labels=10,
        n=n,
        phase=phase,
        part=part,
        kind="policy" if part == "visual" else "main",
        src="SPAR",
        suite="Long",
    )


class SourceTests(unittest.TestCase):
    def test_full_panel_hash_file_requires_complete_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "hashes.txt"
            a, b = "a" * 64, "b" * 64
            with self.assertRaises(ValueError):
                write_hashes(target, [(a, b)], 2)
            self.assertFalse(target.exists())
            self.assertEqual(write_hashes(target, [(b, a), (a, b)], 2), 2)
            self.assertEqual(target.read_text().splitlines(), [a, b])
            with self.assertRaises(FileExistsError):
                write_hashes(target, [(a, b)], 1)

    def test_only_labeled_sources(self):
        self.assertEqual(turbo_kind("expert_extra-x"), "expert")
        self.assertEqual(turbo_kind("teacher-x"), "teacher")
        self.assertIsNone(turbo_kind("student-x"))
        self.assertIsNone(turbo_kind("other"))

    def test_source_masks_are_not_trajectory_truncations(self):
        source = raw()
        source["messages"] = json.dumps(source["messages"])
        item, state, cameras = dialogue(source)
        self.assertEqual(len(item["actions"]), 2)
        self.assertEqual(state, [41, 3, 23, 0, 0, 0, 8])
        self.assertEqual(item["supervised"], [False, True])
        self.assertNotIn("explanation", str(item))
        self.assertEqual(len(cameras), 2)

    def test_invalid_turns(self):
        x = packed([1, 2, 3, 0, 0, 0, 0])
        x["arm"].pop("yaw")
        with self.assertRaises(ValueError):
            vector(x)
        row = raw()
        row["loss_message_indices"] = [2]
        with self.assertRaises(ValueError):
            dialogue(row)
        with self.assertRaises(ValueError):
            validate(dict(messages=row["messages"], loss_message_indices=[1]))

    def test_real_rgb_validation_on_generated_frame(self):
        try:
            import numpy  # noqa: F401
            from PIL import Image
        except ImportError:
            self.skipTest("Install the data extra for PNG tests")
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)
            fake = Image.new("RGB", (512, 512), (128, 40, 240))
            buf = io.BytesIO()
            fake.save(buf, format="PNG")
            name = hashlib.sha256(fake.tobytes()).hexdigest() + ".png"
            (src / name).write_bytes(buf.getvalue())
            stage_image("images/" + name, src, src / "export")
            ref = {"path": name, "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
            self.assertEqual(media([ref], src)[0].shape, (512, 512, 3))
            with self.assertRaises(ValueError):
                stage_image("../" + name, src, src / "export")
            with self.assertRaises(ValueError):
                media([dict(ref, sha256="0" * 64)], src)


class PlannerTests(unittest.TestCase):
    def test_schedule_boundaries(self):
        for stage, count, peak, i in (("visual", 64, 1e-5, 4), ("sft", 1024, 7e-6, 52)):
            self.assertAlmostEqual(rate(stage, i, count), peak)
            self.assertAlmostEqual(rate(stage, count, count), 1e-6)
        self.assertEqual(rate("sft", 640, 1024), 7e-6)

    def test_partial_updates_account_for_every_target(self):
        rows = [document(i, 3, i // 3 + 1) for i in range(7)]
        p = make_plan(rows, "sft", "test", capacity=6)
        self.assertEqual(sum(r["answers"] for r in p["steps"]), 21)
        self.assertEqual(p, make_plan(rows, "sft", "test", capacity=6))
        self.assertEqual([r["stage"] for r in p["steps"]], [1, 1, 2, 2, 3])
        with self.assertRaises(ValueError):
            make_plan(rows, "sft", "test", capacity=6, strict=True)

    def test_later_windows_never_overtake_earlier_windows(self):
        rows = [document(i, n=2) for i in range(180)]
        rows[5].update(group="long-scene", offset=0)
        rows[6].update(group="long-scene", offset=12)
        plan = make_plan(rows, "sft", "example", capacity=12, strict=True)
        step_of = {
            key: update["step"]
            for update in plan["steps"]
            for batch in update["microbatches"]
            for key in batch
        }
        self.assertEqual(len(plan["steps"]), 30)
        self.assertLess(step_of["5"], step_of["6"])

    def test_paired_feedback_stays_together(self):
        a, b = [
            dict(document(i, part="visual", key="pair"), group="scene", kind="feedback") for i in (1, 2)
        ]
        c = document(3, part="visual")
        p = make_plan([a, b, c], "visual", "test", capacity=2)
        ids = [{k for m in row["microbatches"] for k in m} for row in p["steps"]]
        self.assertIn({"1", "2"}, ids)
        with self.assertRaises(ValueError):
            make_plan([a, b], "visual", "test", capacity=1)

    def test_windows_in_order_and_padding_bounded(self):
        docs = {str(i): document(i) for i in range(3)}
        docs["0"]["tokens"] = 65536
        self.assertEqual(pack(["1", "0", "2"], docs), [["0", "1"], ["2"]])
        with self.assertRaises(ValueError):
            pack(["0"], docs, token_cap=50)


if __name__ == "__main__":
    unittest.main()
