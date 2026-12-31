"""Verify isolated training inputs independently of the model download."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset import verify as release
from dataset._frozen_images import SHARDS, verify_files
from dataset.frozen import INPUTS
from eval import verify_model


class ReleaseTests(unittest.TestCase):
    def test_rejects_another_checkpoint_before_reading_weights(self):
        swapped = {**release.MODEL, "model.safetensors": "0" * 64}
        with (
            patch.object(verify_model, "manifest", return_value=swapped),
            patch.object(verify_model, "verify") as verify,
        ):
            with self.assertRaisesRegex(ValueError, "model.safetensors"):
                release.check_policy(Path("other"))
            verify.assert_not_called()

    def test_release_contains_only_public_artifacts(self):
        self.assertFalse(release.MODEL.keys() & release.TRAINING.keys())
        files = release.TRAINING
        self.assertEqual(set(files), set(INPUTS) | set(SHARDS))
        self.assertTrue(
            all(
                name.split("/")[0]
                in {
                    "language",
                    "visual",
                    "sft",
                    "plans",
                    "images",
                    "manifest.json",
                }
                for name in files
            )
        )
        self.assertEqual((len(INPUTS), len(SHARDS)), (15, 27))
        with (
            patch.object(verify_model, "manifest", return_value=release.MODEL),
            patch.object(verify_model, "verify", return_value={"valid": True}) as verify,
        ):
            self.assertEqual(release.check_policy(Path("model")), {"valid": True})
            verify.assert_called_once_with(Path("model"), release.MODEL["model.safetensors"])

    def test_manifest_compatibility_is_file_specific(self):
        release.check_digest("manifest.json", release.ORIGINAL_MANIFEST)
        release.check_digest("manifest.json", release.TRAINING["manifest.json"])
        with self.assertRaises(ValueError):
            release.check_digest("manifest.json", "0" * 64)
        with self.assertRaises(ValueError):
            release.check_digest("visual/units.jsonl", release.ORIGINAL_MANIFEST)

    def test_offline_course_needs_only_training_inputs(self):
        # An older checksum file may also list files absent from this training-only copy.
        expected = {name: hashlib.sha256(name.encode()).hexdigest() for name in (*INPUTS, *SHARDS)}
        with tempfile.TemporaryDirectory() as tmp, patch.object(release, "TRAINING", expected):
            root = Path(tmp)
            lines = "".join(f"{digest}  {name}\n" for name, digest in expected.items())
            (root / "SHA256SUMS").write_text(lines + "0" * 64 + "  README.md\n")
            for name in INPUTS:
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_bytes(name.encode())
            self.assertEqual(release.check_data(root, metadata_only=True)["verified_files"], 15)
            verify_files(root, INPUTS, True)
            for name in SHARDS:
                (root / name).write_bytes(name.encode())
            self.assertEqual(release.check_data(root)["verified_files"], 42)
            verify_files(root, INPUTS, False)
            target = "plans/lengths.jsonl"
            (root / target).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, target):
                release.check_data(root, metadata_only=True)
            # Editing the local checksum cannot substitute for the source-controlled lock.
            (root / "SHA256SUMS").write_text(
                lines.replace(expected[target], hashlib.sha256(b"changed").hexdigest())
            )
            with self.assertRaisesRegex(ValueError, target):
                verify_files(root, INPUTS, False)

    def test_image_archive_corruption(self):
        records = release.TRAINING

        def file_digest(path):
            return "" if path.suffix == ".tar" else records[path.as_posix()]

        with patch.object(release, "sha", side_effect=file_digest):
            with self.assertRaisesRegex(ValueError, "images-000"):
                release.check_data(Path("."))
