"""Offline regression tests for the public entry points. No network or GPU required."""

import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD = ROOT / "dataset/download.sh"
PIPELINE = ROOT / "train/run_pipeline.sh"


class Launchers(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.work = self.tmp / "external work"
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.tmp),
            "WORK_DIR": str(self.work),
            "HF_HUB_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def invoke(self, script, *args, success=True, **env):
        result = subprocess.run(
            ["bash", str(script), *args],
            env=self.env | env,
            text=True,
            cwd=self.tmp,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_download_modes(self):
        for name in ("metadata", "train", "model"):
            output = self.invoke(DOWNLOAD, name, "--dry-run")
            self.assertNotIn("Language-SFT", output)
            if name == "model":
                self.assertIn("zcheng256/RunUp-4B", output)
                self.assertIn("dataset.verify --visual-model", output)
                self.assertNotIn("Qwen/Qwen", output)
                self.assertNotIn("--repo-type dataset", output)
            else:
                self.assertIn("zcheng256/RunUp-4B-Data --repo-type dataset", output)
                self.assertIn("Qwen/Qwen3.5-4B", output)
                lock = json.loads((ROOT / "train/configs/base_model.json").read_text())
                self.assertIn(lock["revision"], output)
                self.assertIn("--include", output)
                self.assertNotIn("verification/", output)
                self.assertNotIn("outcomes/", output)
                self.assertEqual("--tokenizer" in output, name == "metadata")
        self.assertFalse(self.work.exists())

    def test_download_snapshots(self):
        inputs = set(json.loads((ROOT / "dataset/training_manifest.json").read_text()))
        data = "63172b43de69d3bc6ac8c626119ad73dcd406ccc"
        model = "1e2137a9a282f387e218f49688911bca7851bf93"
        archive = "9443c17a87922cbf25d8ce6c99e65bc3ba59a53c"
        for mode in ("metadata", "train", "model"):
            with self.subTest(mode=mode):
                output = self.invoke(DOWNLOAD, mode, "--dry-run")
                commands = [shlex.split(line) for line in output.splitlines()]
                own = [
                    c for c in commands if c[:2] == ["hf", "download"] and c[2].startswith("zcheng256/")
                ]
                self.assertEqual(len(own), 1)
                cmd = own[0]
                self.assertEqual(cmd[cmd.index("--revision") + 1], model if mode == "model" else data)
                if mode != "model":
                    names = {cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--include"}
                    expected = {k for k in inputs if mode == "train" or not k.endswith(".tar")}
                    self.assertEqual(names, expected | {"SHA256SUMS"})
                self.assertIn("--downloaded", output)
        self.assertEqual(
            json.loads((ROOT / "eval/configs/latency.json").read_text())["revision"], archive
        )
        self.assertIn("--revision " + archive, (ROOT / "eval/README.md").read_text())

        for name in ("outcomes/local.csv", "verification/local.csv", "README.md"):
            with self.subTest(existing=name), tempfile.TemporaryDirectory(dir=self.tmp) as folder:
                marker = Path(folder) / name
                marker.parent.mkdir(exist_ok=True)
                marker.write_text("keep")
                output = self.invoke(DOWNLOAD, "train", "--dry-run", DATASET=folder, success=False)
                self.assertIn("fresh", output)
                self.assertNotIn("hf download", output)
                self.assertEqual(marker.read_text(), "keep")

    def test_default_is_a_plan(self):
        output = self.invoke(PIPELINE, "all", MODEL="/unrelated/checkpoint")
        steps = [x for x in output.splitlines() if x.startswith("TRAIN_STAGE=")]
        self.assertEqual(
            [x.split()[0] for x in steps],
            ["TRAIN_STAGE=" + s for s in ("features", "language", "visual", "visual_sft")],
        )
        self.assertIn("UNTIL=2560", steps[-1])
        self.assertIn("visual_sft/ckpt/checkpoint-2560", output)
        self.assertNotIn("/unrelated/checkpoint", output)
        self.assertIn('"episodes": 2000', output)
        self.assertFalse(self.work.exists())

    def test_tensor_probe_requires_import(self):
        for name in ("all", "train"):
            text = self.invoke(PIPELINE, name, "--dry-run")
            phases = [
                "dataset.frozen",
                "train.audit --inputs",
                "train.tensor_audit",
                "TRAIN_STAGE=features",
            ]
            indexes = [text.index(s) for s in phases]
            self.assertEqual(indexes, sorted(indexes))
        readme = (ROOT / "train/README.md").read_text()
        self.assertNotIn("tensor_audit", readme.split("## Run stages separately\n")[0])
        self.assertLess(readme.index("pipeline.sh import --execute"), readme.index("tensor_audit"))
        self.assertFalse(self.work.exists())

    def test_public_model_evaluation(self):
        output = self.invoke(PIPELINE, "eval", "--dry-run")
        self.assertIn("models/RunUp-4B ", output)
        self.assertIn('"episodes": 2000', output)
        self.assertNotIn("TRAIN_STAGE", output)
        self.assertFalse(self.work.exists())

    def test_standard_evaluation_ignores_inherited_panel_and_label(self):
        prior = dict(EPISODES=str(ROOT / "eval/configs/subset_400.json"), EVAL_STEP="256")
        for stage in ("eval", "all"):
            with self.subTest(stage=stage):
                preview = self.invoke(PIPELINE, stage, "--dry-run", **prior)
                self.assertIn('"episodes": 2000', preview)
                self.assertNotIn('"episodes": 400', preview)

    def test_errors_before_any_jobs(self):
        self.invoke(DOWNLOAD, "control", success=False)
        self.invoke(DOWNLOAD, "model", "--dry-run", VISUAL=str(ROOT), success=False)
        self.invoke(PIPELINE, "--execute", success=False)
        self.invoke(PIPELINE, "all", "--execute", "--dry-run", success=False)
        self.assertIn(
            "Choose a new RUN",
            self.invoke(PIPELINE, "all", "--execute", RUN=str(self.tmp), success=False),
        )
        self.assertFalse(self.work.exists())

    def test_failed_import_stops_pipeline(self):
        output = self.invoke(PIPELINE, "all", "--execute", success=False)
        self.assertIn("train.verify", output)
        self.assertNotIn("dataset.frozen", output)
        self.assertNotIn("TRAIN_STAGE", output)
        self.assertFalse(self.work.exists())
