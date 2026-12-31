"""Offline tests of model identity, checkpoint labels and launcher preflight."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from eval import launch, verify_model
from eval.protocol import ROOT, read, sha


class CheckpointIdentity(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.model = self.root / "custom directory"
        self.model.mkdir()
        self.env = {"PATH": os.environ["PATH"], "WORK_DIR": str(self.root), "CUDA_VISIBLE_DEVICES": ""}
        patch_env = patch.dict(os.environ, self.env, clear=True)
        patch_env.start()
        self.addCleanup(patch_env.stop)
        shapes = patch.object(verify_model, "expected_shapes", return_value={"test": (1,)})
        shapes.start()
        self.addCleanup(shapes.stop)
        self.save("config.json", model_type="qwen3_5")
        self.save("tokenizer_config.json", pad_token="pad")
        self.save("tokenizer.json", model="sample")
        self.save("processor_config.json", processor_class="example")
        template = ROOT / "third_party" / "TurboRUA" / verify_model.TEMPLATE
        (self.model / "chat_template.jinja").write_bytes(template.read_bytes())
        header = json.dumps({"test": dict(dtype="BF16", shape=[1], data_offsets=[0, 2])}).encode()
        self.weights = self.model / "model.safetensors"
        self.weights.write_bytes(len(header).to_bytes(8, "little") + header + b"ab")

    def save(self, name, **fields):
        (self.model / name).write_text(json.dumps(fields))

    def preview(self):
        with (
            patch.dict(os.environ, MODEL=str(self.model)),
            patch.object(sys, "argv", ["launch", "--dry-run"]),
            redirect_stdout(io.StringIO()) as out,
        ):
            launch.main()
        return json.loads(out.getvalue())

    def test_local_step_and_receipt(self):
        self.save("trainer_state.json", global_step=640)
        self.save("course_state.json", stage="visual_sft", step=640)
        with self.assertRaisesRegex(ValueError, "Uncommitted"):
            launch.inspect_model(self.model)
        hashes = {p.name: sha(p) for p in self.model.iterdir()}
        self.save("ready.json", stage="visual_sft", step=640, model_sha256=hashes)
        result = self.preview()
        self.assertEqual(result["checks"], ["panel", "checkpoint"])
        self.assertEqual(result["checkpoint"]["step"], 640)
        with patch.dict(os.environ, EVAL_STEP="2560"), self.assertRaisesRegex(ValueError, "Conflicting"):
            launch.inspect_model(self.model)
        self.save("ready.json", stage="visual_sft", step=100, model_sha256=hashes)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            launch.inspect_model(self.model)
        self.save("ready.json", stage="visual_sft", step=640, model_sha256=hashes)
        self.weights.write_bytes(self.weights.read_bytes()[:-1] + b"c")
        with self.assertRaisesRegex(ValueError, "receipt"):
            launch.inspect_model(self.model)

    def test_custom_export(self):
        with self.assertRaisesRegex(ValueError, "Cannot infer"):
            launch.inspect_model(self.model)
        with patch.dict(os.environ, EVAL_STEP="12"):
            self.assertEqual(self.preview()["checkpoint"]["step"], 12)
            self.weights.write_bytes(self.weights.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "payload"):
                launch.inspect_model(self.model)

    def test_shards_and_tied_weights(self):
        self.save("trainer_state.json", global_step=32)
        self.save("config.json", model_type="qwen3_5", tie_word_embeddings=True)
        shapes = {"test": (1,), verify_model.HEAD: (1,)}
        with patch.object(verify_model, "expected_shapes", return_value=shapes):
            self.assertEqual(self.preview()["checkpoint"]["step"], 32)
            second = self.model / "model-2.safetensors"
            header = json.dumps(
                {verify_model.HEAD: dict(dtype="BF16", shape=[1], data_offsets=[0, 2])}
            ).encode()
            second.write_bytes(len(header).to_bytes(8, "little") + header + b"cd")
            index = {"test": self.weights.name, verify_model.HEAD: second.name}
            self.save("model.safetensors.index.json", weight_map=index)
            self.assertEqual(self.preview()["checkpoint"]["step"], 32)
            index["test"] = second.name
            self.save("model.safetensors.index.json", weight_map=index)
            with self.assertRaisesRegex(ValueError, "Shard index"):
                launch.inspect_model(self.model)

    def test_published_sha(self):
        manifest = read(ROOT / "dataset/model_manifest.json")
        hashes = {"model.safetensors": manifest["model.safetensors"]}
        self.assertEqual(
            launch.checkpoint_step(self.model, hashes, manifest), (2560, "published_sha256")
        )
        with patch.dict(os.environ, EVAL_STEP="640"), self.assertRaisesRegex(ValueError, "Conflicting"):
            launch.checkpoint_step(self.model, hashes, manifest)
        with self.assertRaisesRegex(ValueError, "inference file"):
            launch.checkpoint_step(self.model, hashes, {**manifest, "tokenizer.json": "other"})

    def test_damaged_manifest_cannot_fall_back_to_an_explicit_step(self):
        (self.model / "SHA256SUMS").write_text("fixture")
        with (
            patch.dict(os.environ, EVAL_STEP="2560"),
            patch.object(launch, "manifest", return_value={"model.safetensors": "unexpected"}),
            self.assertRaisesRegex(ValueError, "SHA256SUMS"),
        ):
            launch.inspect_model(self.model)

    def test_wrapper_rejects_wrong_values_before_running(self):
        for stage, values in (
            ("eval", dict(MODEL=str(self.root / "missing"))),
            ("eval", dict(VISUAL=str(self.root / "missing"))),
        ):
            with self.subTest(stage=stage, values=values):
                result = subprocess.run(
                    ["bash", str(ROOT / "train/run_pipeline.sh"), stage, "--dry-run"],
                    cwd=self.root,
                    env=self.env | values,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("TRAIN_STAGE", result.stdout)
                self.assertFalse((self.root / "eval").exists())

    def test_panel_preview_without_model(self):
        args = ["bash", str(ROOT / "eval/eval_libero.sh"), "--dry-run"]
        result = json.loads(subprocess.check_output(args, cwd=self.root, env=self.env))
        self.assertEqual(result["checks"], ["panel"])
        self.assertFalse(result["gpu_execution"])
        self.assertNotIn("checkpoint", result)
        for step in ("0", "-3", "abc", ""):
            result = subprocess.run(args, env=self.env | {"EVAL_STEP": step}, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"EVAL_STEP", result.stderr)


if __name__ == "__main__":
    unittest.main()
