"""Exercise interpreter selection without GPU libraries or real workers."""

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from train import __main__ as launcher

ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve() / "work directory"
        self.verl = self.work / "repo/3rdparty/verl/src"
        tokenizer = self.verl / "verl/utils/tokenizer/__init__.py"
        tokenizer.parent.mkdir(parents=True)
        tokenizer.touch()
        self.envs = self.work / "envs"
        self.check = self.work / "python3"
        self.check.write_text(
            '#!/bin/bash\n[[ "$1 $2" == "-I -B" && "$3" == */scripts/verify_upstream.py && "$4" == "$WORK_DIR/repo" ]]\n'
        )
        self.check.chmod(0o755)

    def stub(self, env):
        py = env / "bin/python"
        py.parent.mkdir(parents=True)
        py.write_text(
            '#!/bin/bash\nprintf "%s\\n" "$0" "$PYTHONPATH" "$VIRTUAL_ENV" "$PYTHONNOUSERSITE" "$*"\n'
        )
        py.chmod(0o755)
        return str(py)

    def launch(self, script, *args, **extra):
        return subprocess.run(
            ["bash", str(ROOT / "train" / script), *args],
            cwd=self.work,
            capture_output=True,
            text=True,
            env=dict(
                PATH=f"{self.work}:{os.environ['PATH']}",
                WORK_DIR=str(self.work),
                PYTHONPATH="/stale/site-packages",
                CUDA_VISIBLE_DEVICES="",
                **extra,
            ),
        )

    def test_all_stages_use_frozen_environment(self):
        env = self.envs / "runup-train"
        expected = [self.stub(env), str(self.verl), str(env), "1"]
        for name, stage in (
            ("run_language", "language"),
            ("prepare_features", "features"),
            ("run_visual", "visual"),
            ("run_sft", "sft"),
        ):
            with self.subTest(stage=stage):
                result = self.launch(name + ".sh", "--execute")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.splitlines(),
                    [*expected, f"-B -m train {stage} --execute"],
                )

    def test_upstream_uses_verl_with_sft_overlay(self):
        env = self.envs / "verl"
        py = self.stub(env)
        extra = {"RUNUP_TRAIN_PROFILE": "upstream"}
        self.assertNotEqual(self.launch("run_sft.sh", "--execute", **extra).returncode, 0)
        overlay = self.envs / "sft"
        self.stub(overlay)  # Even if this path exists, it must never be the interpreter.
        result = self.launch("run_sft.sh", "--execute", **extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                py,
                f"{overlay}:{self.verl}",
                str(env),
                "1",
                "-B -m train sft --execute",
            ],
        )

    def test_source_drift_stops_before_worker(self):
        self.stub(self.envs / "runup-train")
        self.check.write_text("#!/bin/bash\nexit 12\n")
        result = self.launch("run_language.sh", "--execute")
        self.assertEqual(result.returncode, 12)
        self.assertEqual(result.stdout, "")

    def test_missing_environment_never_falls_back_to_system_python(self):
        result = self.launch("run_language.sh", "--execute")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("runup-train/bin/python", result.stderr)
        self.assertFalse((self.work / "runs").exists())

    def test_runtime_drift_stops_direct_execution_before_recovery(self):
        with (
            patch.dict(os.environ, RUNUP_TRAIN_PROFILE="training"),
            patch.object(launcher, "WORK", self.work),
            patch.object(
                launcher, "runtime_report", return_value={"differences": {"torch": {}}}
            ) as check,
            patch.object(launcher, "preflight") as preflight,
            patch.object(launcher.subprocess, "run") as run,
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(SystemExit, "Runtime mismatch"),
        ):
            launcher.main(["sft", "--resume", "8", "--recover", "--execute"])
        check.assert_called_once_with("training", full=True)
        preflight.assert_not_called()
        run.assert_not_called()
        self.assertFalse((self.work / "runs").exists())
