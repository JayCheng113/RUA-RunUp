"""Check local snapshots and drift detection without downloading model weights."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from train import verify
from train.recipe import CONFIG, cfg, load, save


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        for name in (
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "preprocessor_config.json",
        ):
            save(self.model / name, {"test": name})
        self.shards = ["model-1.safetensors", "model-2.safetensors"]
        for i, name in enumerate(self.shards):
            (self.model / name).write_bytes(bytes([1 + i]) * 32)
        save(self.model / verify.INDEX, {"weight_map": dict(zip(("left", "right"), self.shards))})
        self.lock = self.root / "manifest.json"
        self.data = dict(
            repo_id=cfg["base_model"],
            revision="example",
            sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.model.iterdir()},
        )
        save(self.lock, self.data)
        patcher = patch.object(verify, "BASE_LOCK", self.lock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_matching_snapshot(self):
        report = verify.verify_base(self.model)
        self.assertEqual(report["mode"], "reference")
        self.assertEqual(set(report["verified_files"]), set(self.data["sha256"]))

    def test_corrupt_shard_rejected_before_launch(self):
        path = self.model / self.shards[0]
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify.verify_base(self.model)
        self.assertEqual(verify.verify_base(self.model, custom=True)["mode"], "custom")
        path.unlink()
        for custom in (True, False):
            with self.assertRaises(FileNotFoundError):
                verify.verify_base(self.model, custom=custom)

    def test_extra_weights_are_rejected(self):
        (self.model / "model.safetensors").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "Unexpected base-model shards"):
            verify.verify_base(self.model)

    def test_mismatched_index_rejected_even_when_shards_are_present(self):
        save(
            self.model / verify.INDEX, {"weight_map": {"left": self.shards[0], "right": self.shards[0]}}
        )
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify.verify_base(self.model)

    def test_vocabulary_and_cpu_package_pin(self):
        tok = self.model / "tokenizer.json"
        with patch.object(verify, "installed", return_value="0.22.2"):
            self.assertEqual(verify.verify_tokenizer(tok)["tokenizers"], "0.22.2")
        with (
            patch.object(verify, "installed", return_value="0.22.1"),
            self.assertRaisesRegex(ValueError, "0.22.2"),
        ):
            verify.verify_tokenizer(tok)
        tok.write_text("different")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify.verify_tokenizer(tok)


class RuntimeTests(unittest.TestCase):
    def test_reference_manifest_and_seed(self):
        self.assertEqual(cfg["training_seed"], 20261204)
        self.assertEqual(set(cfg["save_steps"]), {"language", "visual", "visual_sft"})
        self.assertEqual(cfg["base_model"], load(verify.BASE_LOCK)["repo_id"])
        digests = load(verify.BASE_LOCK)["sha256"]
        self.assertEqual(len([name for name in digests if name.endswith(".safetensors")]), 2)
        self.assertTrue(all(len(bytes.fromhex(v)) == 32 for v in digests.values()))
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            verify.INDEX,
        ):
            self.assertIn(name, digests)

    def test_topology_is_checked_before_launch(self):
        import sys
        from types import SimpleNamespace

        for count in (0, 2, 8, 16):
            torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: count))
            with self.subTest(devices=count), patch.dict(sys.modules, torch=torch):
                if count == 8:
                    verify.check_devices()
                else:
                    with self.assertRaisesRegex(RuntimeError, "eight"):
                        verify.check_devices()

    def test_upstream_checks_commit_scripts_and_patch_series(self):
        from scripts import verify_upstream

        pinned = load(verify.RUNTIME_LOCK)["turborua_revision"]
        for head, diff, other, accepted in [
            (pinned, "", "", True),
            ("0" * 40, "", "", False),
            (pinned, "3rdparty/verl/UPSTREAM", "", False),
            (pinned, "", "verl/untracked.py", False),
        ]:
            with (
                self.subTest(head=head, diff=diff, other=other),
                patch.object(
                    verify_upstream.subprocess,
                    "check_output",
                    side_effect=[str(CONFIG.parent), head, diff, "", other, "tree"],
                ),
                patch.object(verify_upstream.subprocess, "run") as check,
            ):
                if accepted:
                    result = verify_upstream.verify(CONFIG.parent)
                    self.assertEqual(result["verl_tree"], "tree")
                    self.assertEqual(check.call_args.args[0][-1], "--check")
                    self.assertNotIn("VERL_CHANGE_IN_PROGRESS", check.call_args.kwargs["env"])
                    self.assertTrue(check.call_args.kwargs["check"])
                else:
                    with self.assertRaises(ValueError):
                        verify_upstream.verify(CONFIG.parent)
                    check.assert_not_called()

    def test_direct_dependencies_match_the_constraints(self):
        pins = dict(
            line.split("==")
            for line in CONFIG.with_name("cpu-constraints.txt").read_text().splitlines()
            if line and not line.startswith("#")
        )
        self.assertEqual(pins, load(verify.RUNTIME_LOCK)["profiles"]["data"])
        self.assertEqual(pins["tokenizers"], "0.22.2")

    def test_runtime_report_surfaces_missing_and_mismatched_packages(self):
        with patch.object(
            verify, "installed", side_effect=lambda n: "different" if n == "torch" else None
        ):
            result = verify.runtime_report("training")
        self.assertEqual(result["differences"]["torch"]["installed"], "different")
        self.assertIsNone(result["differences"]["liger-kernel"]["installed"])
        self.assertNotIn("tokenizers", result["differences"])
        self.assertIn("tokenizers", result["packages"])

    def test_custom_base_mode_changes_only_with_explicit_flag(self):
        from train.__main__ import parse

        self.assertFalse(parse(["sft", "--dry-run"])[-1])
        self.assertTrue(parse(["sft", "--custom-base", "--dry-run"])[-1])


if __name__ == "__main__":
    unittest.main()
