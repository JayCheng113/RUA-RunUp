"""CPU corruption tests using compact synthetic feature and checkpoint files."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from train import checkpoints as cp
from train import recipe


class ArtifactChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def make_features(self):
        recipe.save(self.folder / "index.json", list(range(8)))
        self.index = recipe.sha(self.folder / "index.json")
        for rank in range(8):
            data = self.folder / f"v{rank}.bin"
            data.write_bytes(bytes([rank]) * 4)
            recipe.save(
                self.folder / f"checked{rank}.json",
                dict(rank=rank, num=1, sha=self.index, encoder="sample", shard_sha256=recipe.sha(data)),
            )

    def test_byte_change_rejected_on_extraction_reuse_and_training(self):
        self.make_features()
        with patch.multiple(recipe, FEATURES=self.folder, FEATURE_BYTES=4):
            recipe.check_features()
            (self.folder / "v2.bin").write_bytes(b"abcd")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                recipe.check_feature_shard(self.folder, 2, "sample", self.index, 1)
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                recipe.check_features()

    def test_rank_bound_to_shard_and_untrusted_legacy_cache_refused(self):
        self.make_features()
        with patch.multiple(recipe, FEATURES=self.folder, FEATURE_BYTES=4):
            for suffix in ("v", "checked"):
                ext = ".bin" if suffix == "v" else ".json"
                (self.folder / (suffix + "1" + ext)).write_bytes(
                    (self.folder / (suffix + "0" + ext)).read_bytes()
                )
            with self.assertRaisesRegex(ValueError, "rank"):
                recipe.check_features()
            recipe.save(self.folder / "checked1.json", dict(num=1, sha=self.index, encoder="sample"))
            with self.assertRaisesRegex(ValueError, "legacy"):
                recipe.check_features()

    def model(self, step):
        for name in ("config", "processor_config", "tokenizer", "tokenizer_config"):
            recipe.save(self.folder / (name + ".json"), {"type": "example"})
        recipe.save(self.folder / "trainer_state.json", {"global_step": step})
        (self.folder / "model.safetensors").write_bytes(b"1234")

    def training_state(self, step, next_batch):
        self.model(step)
        recipe.save(
            self.folder / "course_state.json",
            dict(stage="visual", signature="current", step=step, next=next_batch),
        )
        tag = f"global_step{step}"
        (self.folder / "latest").write_text(tag)
        folder = self.folder / tag
        folder.mkdir()
        (folder / "mp_rank_00_model_states.pt").write_bytes(b"zero")
        (self.folder / "scheduler.pt").write_bytes(b"lr")
        for rank in range(8):
            (folder / f"rank_{rank}_optim_states.pt").write_bytes(b"adam")
            (self.folder / f"rng_state_{rank}.pth").write_bytes(b"rng")
        cp.commit_checkpoint(self.folder, "visual", step, next_lr=0.2)

    def test_language_parent_requires_stage_step_weights_and_matched_inputs(self):
        self.model(32)
        with (
            patch.object(cp, "language_signature", return_value="L"),
            patch.object(cp, "end_step", return_value=32),
        ):
            ready = cp.commit_checkpoint(self.folder, "language", 32)
            cp.check_parent(self.folder, "visual")
            for change in (
                dict(stage="visual_sft"),
                dict(step=31),
                dict(signature="other"),
                dict(model_sha256={}),
            ):
                with self.subTest(change=change):
                    recipe.save(self.folder / "ready.json", ready | change)
                    with self.assertRaises(ValueError):
                        cp.check_parent(self.folder, "visual")
            recipe.save(self.folder / "ready.json", ready)
            (self.folder / "model.safetensors").write_bytes(b"1235")
            with self.assertRaisesRegex(ValueError, "checksum"):
                cp.check_parent(self.folder, "visual")
            with self.assertRaisesRegex(ValueError, "checksum"):
                cp.check_custom_model(self.folder)

    def test_visual_parent_needs_completed_course_but_can_drop_optimizer(self):
        self.training_state(64, None)
        (self.folder / "scheduler.pt").unlink()
        with (
            patch.object(cp, "end_step", return_value=64),
            patch.object(cp, "signature", return_value="current"),
        ):
            cp.check_parent(self.folder, "visual_sft")
            with patch.object(cp, "signature", return_value="changed"):
                with self.assertRaisesRegex(ValueError, "different course"):
                    cp.check_parent(self.folder, "visual_sft")
            recipe.save(self.folder / "trainer_state.json", {"global_step": 63})
            with self.assertRaisesRegex(ValueError, "Trainer step"):
                cp.check_parent(self.folder, "visual_sft")

    def test_resume_requires_intact_weights_scheduler_and_optimizer(self):
        next_batch = {"lr": 0.2}
        self.training_state(1, next_batch)
        with (
            patch.object(cp, "select", return_value=next_batch),
            patch.object(cp, "signature", return_value="current"),
        ):
            cp._check_save(self.folder, "visual", 1)
            for file in [
                "model.safetensors",
                "scheduler.pt",
                "global_step1/rank_6_optim_states.pt",
                "rng_state_1.pth",
            ]:
                with self.subTest(file=file):
                    target = self.folder / file
                    original = target.read_bytes()
                    target.write_bytes(b"x" * len(original))
                    with self.assertRaisesRegex(ValueError, "checksum"):
                        cp._check_save(self.folder, "visual", 1)
                    target.write_bytes(original)

    def test_uncommitted_model_and_extra_shards_fail(self):
        self.model(32)
        recipe.save(self.folder / "course_state.json", {})
        with self.assertRaisesRegex(ValueError, "Uncommitted"):
            cp.check_custom_model(self.folder)
        (self.folder / "extra.safetensors").write_bytes(b"shard")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            cp.commit_checkpoint(self.folder, "language", 32)
        self.assertFalse((self.folder / "ready.json").exists())

    def test_processor_export_exception_is_limited_to_pinned_pair(self):
        base, model = self.folder / "base", self.folder / "model"
        for path in [base, model]:
            path.mkdir()
            recipe.save(path / "config.json", {"text_config": {"vocab_size": 4}})
            recipe.save(path / "tokenizer_config.json", {"pad_token": "pad"})
            recipe.save(
                path / "tokenizer.json", {"pre_tokenizer": path.name, "model": {"vocab": {"A": 1}}}
            )
        config = self.folder / "train/configs"
        config.mkdir(parents=True)
        (self.folder / "dataset").mkdir()
        recipe.save(
            config / "base_model.json",
            {"sha256": {"tokenizer.json": recipe.sha(base / "tokenizer.json")}},
        )
        recipe.save(
            self.folder / "dataset/model_manifest.json",
            {"tokenizer.json": recipe.sha(model / "tokenizer.json")},
        )
        with patch.object(cp, "REPO", self.folder):
            cp.check_initialization(base, model)
            recipe.save(model / "tokenizer_config.json", {"pad_token": "unexpected"})
            with self.assertRaisesRegex(ValueError, "pad_token"):
                cp.check_initialization(base, model)
            recipe.save(
                model / "tokenizer.json", {"pre_tokenizer": "other", "model": {"vocab": {"A": 1}}}
            )
            with self.assertRaisesRegex(ValueError, "pre_tokenizer"):
                cp.check_initialization(base, model)


if __name__ == "__main__":
    unittest.main()
