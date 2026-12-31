"""Source decisions and command-level intervention semantics, without MuJoCo."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_process import replay, teacher


class TeacherTest(unittest.TestCase):
    def test_source_manifest_and_export(self):
        rows = teacher.read_sources()
        self.assertEqual(sum(len(r["actions"]) for r in rows.values()), 7889)
        self.assertEqual(sum(r["mode"] == "normal" for r in rows.values()), 398)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.jsonl"
            teacher.materialize(rows, path)
            chosen = replay.validate(map(json.loads, path.read_bytes().splitlines()))
            self.assertEqual(len(chosen), 506)
            self.assertEqual(sum(r["selected"] for r in chosen), 495)
            self.assertFalse(any(r["excluded_by"] for r in chosen))
            self.assertEqual(len({tuple(r["init"]) for r in chosen}), 296)
            with self.assertRaises(FileExistsError):
                teacher.materialize(rows, path)

    def test_replacement_and_append(self):
        rows = teacher.read_sources()
        for r in rows.values():
            if r["mode"] == "normal":
                continue
            k = r["fork_turn"] - 1
            issued = r["actions"][k]
            commands, masked = replay.execution(r, k, issued)
            self.assertTrue(masked)
            self.assertEqual(commands, r["executed_at_fork"])
            self.assertEqual(len(commands), {"short": 1, "close": 1, "offset": 3, "drop": 8}[r["mode"]])
            after = r["actions"][k + 1]
            self.assertEqual(replay.execution(r, k + 1, after), ([after], False))
        r = {"fork_turn": 1, "intervention_actions": [[0] * 7]}
        self.assertEqual(replay.execution(r, 0, [1] * 7), ([[1] * 7, [0] * 7], True))

    def test_invalid_digest(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "teacher.json"
            file.write_text("[]")
            with patch.object(teacher, "RECORD", file), self.assertRaisesRegex(ValueError, "SHA|record"):
                teacher.read_sources()
