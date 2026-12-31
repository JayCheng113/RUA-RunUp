"""Offline regression tests for the fixed course and recovery masks."""

import hashlib
import json
import unittest
from pathlib import Path

from data_process.language import reference_bytes
from data_process.prepare import compact
from data_process.provenance import accepted, action_fingerprint, recovery_summary, resolve, sources
from dataset.frozen import BATCHES, COUNTS


class ReferenceCourse(unittest.TestCase):
    def test_published_dialogues(self):
        generated = reference_bytes()
        rows = list(map(json.loads, generated.splitlines()))
        self.assertEqual(len(rows), 224)
        self.assertEqual(sum(len(r["loss_message_indices"]) for r in rows), 2048)
        self.assertEqual(
            hashlib.sha256(generated).hexdigest(),
            "f08076dfae249a0a291392562f43336fe5c5235cb94ea661710aad349f581297",
        )

    def test_ids_and_batches(self):
        raw = sources()
        self.assertEqual(sum(r["source_id"].startswith("libero/") for r in raw.values()), 1946)
        layout = json.loads(
            (Path(__file__).resolve().parents[1] / "dataset/records/layout.json").read_bytes()
        )
        for name, (documents, steps, _) in COUNTS.items():
            schedule = layout[name]
            self.assertEqual(len(schedule), steps)
            self.assertEqual(
                sorted(i for step in schedule for b in step for i in b), list(range(documents))
            )
            self.assertEqual(hashlib.sha256(compact(schedule).encode()).hexdigest(), BATCHES[name])

    def test_selects_alternatives_and_rejects_changed_actions(self):
        item = dict(
            id="turbo-teacher-1",
            suite="libero_goal",
            task_id=3,
            actions=[[1, 0, 0, 0, 0, 0, 0]],
            supervised=[True],
        )
        decision = dict(
            id="teacher-1",
            source_id="teacher-1",
            key="libero_goal-3",
            origin="teacher",
            result="alternate_same_scene",
            source_turns=1,
            actions_mask_sha256=action_fingerprint(item["actions"], item["supervised"]),
        )
        selection = accepted([decision])
        self.assertEqual(resolve(item, selection)["id"], "teacher-1")
        self.assertIsNone(resolve(item, accepted([dict(decision, result="held_out")])))
        with self.assertRaises(ValueError):
            resolve(dict(item, supervised=[False]), selection)
        with self.assertRaises(ValueError):
            resolve(dict(item, actions=[[0] * 7]), selection)

    def test_recovery_mask_uses_recorded_turn_numbers(self):
        event = dict(
            sample_id="a",
            source="SPAR",
            suite="Goal",
            event="miss",
            lift_cm="3.2",
            first_close="2",
            reopen="4",
            retry_close="5",
            lift_observed_after="6",
        )
        first = dict(sid="a", source="SPAR", suite="Goal", kind="main", turns=[0, 3, 4, 5])
        review = dict(first, kind="bonus", turns=[3, 4, 5])
        counts = recovery_summary([event], [first, review])
        self.assertEqual(counts["corrections"], 3)
        self.assertEqual(counts["misses"], 1)
        for invalid in (dict(first, turns=[1, 3, 4, 5]), dict(review, turns=[3, 4])):
            with self.assertRaisesRegex(ValueError, "mask"):
                recovery_summary([event], [first, review, invalid])
