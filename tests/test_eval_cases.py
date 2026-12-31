"""Verify explicit selections and case identity without simulator or model imports."""

import csv
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from eval import launch, runtime
from eval.analyze import analyze
from eval.cases import select, validate
from eval.protocol import CONFIG, PANELS, ROOT, key, panel, sha


class SelectedStarts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.run_dir = self.work / "run"
        self.full = PANELS / "libero_all.json"
        self.keys = panel(self.full)
        self.spec = select("3,750,1999", self.keys)
        self.checked = dict(episodes=sha(self.full), selection=self.spec)

    def preview(self, *args, success=True):
        env = dict(os.environ, RUN=str(self.run_dir), EPISODES=str(PANELS / "subset_400.json"), MODEL="")
        env.pop("EVAL_STEP", None)
        result = subprocess.run(
            ["bash", str(ROOT / "eval/eval_libero.sh"), "--dry-run", *args],
            cwd=self.work,
            env=env,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr)
        self.assertFalse(self.run_dir.exists())
        if success:
            return json.loads(result.stdout)

    def test_preserve_indices(self):
        custom = self.preview("--cases", "libero_10:9:49,003,libero_spatial:5:0")
        self.assertEqual(custom["seed"], 64)
        self.assertEqual(custom["simulator_seed"], 7)
        self.assertEqual(custom["selection_sha256"], self.spec["selection_sha256"])
        self.assertEqual(custom["episodes"], 3)
        self.assertEqual([key(row) for row in custom["cases"]], [self.keys[i] for i in (3, 750, 1999)])

    def test_panel_is_explicit(self):
        self.assertEqual(self.preview()["episodes"], 2000)
        for n in (400, 2000):
            self.assertEqual(self.preview("--panel", str(n))["episodes"], n)
        self.preview("--cases", "1", "--cases", "0", success=False)
        self.preview("--panel", "400", "--cases", "1", success=False)
        self.preview("--panel", "1", success=False)

    def test_panel_flag_order_and_conflicts(self):
        cmd = ["bash", str(ROOT / "eval/eval_libero.sh"), "--panel", "400"]
        env = dict(os.environ, MODEL="", RUN=str(self.run_dir))
        text = subprocess.check_output([*cmd, "--dry-run"], text=True, env=env)
        self.assertEqual(json.loads(text)["episodes"], 400)
        conflict = subprocess.run([*cmd, "--dry-run", "--run"], capture_output=True, env=env)
        self.assertEqual(conflict.returncode, 2)
        self.assertFalse(self.run_dir.exists())

    def test_reject_bad_ids(self):
        for value in (
            "",
            "-1",
            "2000",
            "1,",
            "0,0",
            "0,libero_goal:0:0",
            "libero_goal:10:0",
            "libero_10:0:50",
            "unknown:0:0",
            "invalid",
            ",".join(map(str, range(2000))),
        ):
            with self.subTest(value=value[:30]), self.assertRaises(ValueError):
                select(value, self.keys)
        with self.assertRaises(ValueError):
            select("1", panel(PANELS / "subset_400.json"))

    def test_resume_identity(self):
        path = self.work / "checked.json"
        runtime.save(path, self.checked)
        launch.check_selection(path, self.spec)
        for other in (None, select("0,250", self.keys)):
            with self.assertRaisesRegex(ValueError, "selection changed"):
                launch.check_selection(path, other)
        runtime.save(path, dict(episodes=sha(self.full)))
        with self.assertRaisesRegex(ValueError, "selection changed"):
            launch.check_selection(path, self.spec)
        for bad in (
            dict(self.checked, episodes=sha(PANELS / "subset_400.json")),
            dict(self.checked, selection=dict(self.spec, case_indices=[7])),
        ):
            with self.assertRaises(ValueError):
                validate(bad, 2000)

    def test_reject_selected_rows_as_complete_panel(self):
        small = PANELS / "subset_400.json"
        selected = select(",".join(":".join(map(str, k)) for k in panel(small)), self.keys)
        self.assertEqual(len(selected["case_indices"]), 400)
        self.assertEqual(selected["parent_sha256"], CONFIG["panel_sha256"]["libero_all.json"])
        path = self.work / "selected.csv"
        with path.open("w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                ["suite", "task_id", "trial_id", "success", "scope", "index", "selection_sha256"]
            )
            for i in selected["case_indices"]:
                writer.writerow([*self.keys[i], 1, selected["scope"], i, selected["selection_sha256"]])
        with self.assertRaisesRegex(ValueError, "requires --cases"):
            analyze(small, path)


if __name__ == "__main__":
    unittest.main()
