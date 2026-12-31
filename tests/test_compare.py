"""CPU checks for the frozen training log comparison."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from train import recipe
from train.compare import compare, full_record, report


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        runs = patch.object(recipe, "RUNS", self.root / "runs")
        runs.start()
        self.addCleanup(runs.stop)
        self.logs = {}
        for stage, rows in full_record().items():
            self.logs[stage] = [
                dict(
                    step=i,
                    stage=stage,
                    lr=float(r["lr"]),
                    tokens=int(r["input_tokens"]),
                    supervised=int(r["supervised_tokens"]),
                    actions=i * 64 if stage == "language" else 64,
                    merger_lr=float(r["merger_lr"] or 0),
                    loss=float(r["reference_loss"]),
                )
                for i, r in enumerate(rows, 1)
            ]

    def write(self):
        for stage, records in self.logs.items():
            path = recipe.run_path(stage) / "steps.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(row) + "\n" for row in records))

    def test_reference_only_ignores_local_language_plan(self):
        expected = report()
        self.assertEqual(expected["stages"]["language"]["updates"], 32)
        plan = self.root / "data/language/language.json"
        plan.parent.mkdir(parents=True)
        for case, content in (("96 steps", json.dumps({"batches": [{}] * 96})), ("malformed", "{")):
            with self.subTest(plan=case):
                plan.write_text(content, encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, "-B", "-m", "train.compare", "--reference-only"],
                    cwd=recipe.REPO,
                    env=dict(os.environ, WORK_DIR=str(self.root)),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(json.loads(proc.stdout), expected)

    def test_cli_detects_constant_loss(self):
        for row in self.logs["visual"]:
            row["loss"] = 50
        self.write()
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "train.compare", "--full"],
            cwd=recipe.REPO,
            env=dict(os.environ, WORK_DIR=str(self.root)),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertIsNone(result["visual"]["pearson"])
        self.assertIn("constant_loss", result["visual"]["failures"])
        self.assertTrue(result["language"]["passed"])
        self.assertTrue(result["visual_sft"]["passed"])

    def test_rejects_invalid_rows_and_schedule_mismatch(self):
        for stage, key, value in (
            ("language", "actual_lr", 1e-2),
            ("language", "actions", 0),
            ("visual", "merger_lr", 0),
            ("visual", "tokens", 999),
            ("visual_sft", "supervised", 21),
            ("visual_sft", "lr", 1e-4),
            ("visual_sft", "loss", float("nan")),
            ("visual_sft", "step", 3),
        ):
            with self.subTest(key=key), patch.dict(self.logs[stage][0], {key: value}):
                self.write()
                with self.assertRaises(ValueError):
                    compare()

    def test_extra_updates_rejected(self):
        self.logs["visual_sft"].append({})
        self.write()
        with self.assertRaisesRegex(ValueError, "extra log steps"):
            compare()

    def test_complete_training_record(self):
        summary = report()
        self.assertAlmostEqual(summary["gpu_hours"], 10.69418772769833)
        self.assertEqual(summary["stages"]["visual_sft"]["input_tokens"], 126744763)
        self.write()
        exported = self.root / "complete.csv"
        result = compare(export=exported)
        with exported.open() as fp:
            logged = list(csv.DictReader(fp))
        self.assertEqual(len(logged), 2656)
        self.assertEqual(logged[-1]["stage"], "visual_sft")
        self.assertEqual(logged[-1]["reference_loss"], logged[-1]["replay_loss"])
        with self.assertRaises(FileExistsError):
            compare(export=exported)
        self.assertEqual(result["visual_sft"]["steps"], 2560)
        self.assertEqual(result["visual_sft"]["mae"], 0.0)
        self.assertTrue(all(stage["passed"] for stage in result.values()))
        with patch.dict(self.logs["visual_sft"][-1], loss=10.0):
            self.write()
            result = compare()
            self.assertFalse(result["visual_sft"]["passed"])
            self.assertEqual(result["visual_sft"]["largest_error_step"], 2560)
        self.logs["visual_sft"][-1]["lr"] = 0
        self.write()
        with self.assertRaisesRegex(ValueError, "visual_sft step 2560"):
            compare()
        self.logs["visual_sft"].pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "missing"):
            compare()
