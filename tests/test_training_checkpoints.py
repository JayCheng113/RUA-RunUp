"""CPU-only tests for checkpoint selection, initialization and recovery."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from train.checkpoints import check_initialization, install_plan_callback, resume_run
from train.recipe import save


class CheckpointsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "steps.jsonl"
        self.saved = self.root / "ckpt/checkpoint-1"
        self.saved.mkdir(parents=True)
        self.prefix = (json.dumps(dict(stage="visual_sft", step=1, lr=0.1)) + "\n").encode()
        self.tail = b'{"step":2}\n{"ste'
        self.log.write_bytes(self.prefix + self.tail)
        self.partial = self.saved.parent / "checkpoint-3"
        self.partial.mkdir()
        (self.partial / "partial").write_bytes(b"unfinished")

    def resume(self, recover):
        with patch("train.checkpoints._check_save"), patch(
            "train.checkpoints.select", return_value={"lr": 0.1}
        ):
            return resume_run(self.root, "visual_sft", 1, recover=recover)

    def test_log_and_partial_save_are_preserved_before_recovery(self):
        with self.assertRaisesRegex(ValueError, "--recover"):
            self.resume(False)
        self.assertEqual(self.log.read_bytes(), self.prefix + self.tail)
        self.assertTrue(self.partial.exists())
        self.assertFalse((self.root / "recovery").exists())
        backup = self.resume(True)
        self.assertEqual((backup / "steps.jsonl").read_bytes(), self.prefix + self.tail)
        self.assertEqual((backup / "checkpoint-3/partial").read_bytes(), b"unfinished")
        self.assertEqual(self.log.read_bytes(), self.prefix)
        self.assertTrue(self.saved.exists())
        self.assertFalse(self.partial.exists())
        self.assertIsNone(self.resume(False))

    def test_recovery_cannot_skip_a_newer_saved_checkpoint(self):
        save(self.partial / "ready.json", {"step": 3})
        with self.assertRaisesRegex(ValueError, "newer completed"):
            self.resume(True)
        self.assertEqual(self.log.read_bytes(), self.prefix + self.tail)
        self.assertTrue(self.partial.exists())
        self.assertFalse((self.root / "recovery").exists())

    def test_corrupt_saved_prefix_is_never_trimmed(self):
        invalid = b'{"step":4,"stage":"visual_sft","lr":0.1}\n'
        self.log.write_bytes(invalid + self.tail)
        with self.assertRaisesRegex(ValueError, "Log conflicts"):
            self.resume(True)
        self.assertEqual(self.log.read_bytes(), invalid + self.tail)
        self.assertTrue(self.partial.exists())
        self.assertFalse((self.root / "recovery").exists())

    def test_plan_callback_replaces_automatic_epoch_exports(self):
        trainer, backend, callback = Mock(), Mock(), Mock()
        install_plan_callback(trainer, backend, callback)
        trainer.remove_callback.assert_called_once_with(backend.EpochExport)
        trainer.add_callback.assert_called_once_with(callback)

    def test_tokenizer_vocab_special_ids_and_template(self):
        base, model = self.root / "base", self.root / "model"
        for p in [base, model]:
            p.mkdir()
            save(p / "config.json", dict(image_token_id=3, text_config=dict(vocab_size=4)))
            save(p / "tokenizer_config.json", dict(pad_token="pad"))
            save(
                p / "tokenizer.json",
                dict(
                    model=dict(vocab={"A": 1, "B": 2}, merges=["A B"] if p == base else [["A", "B"]]),
                    added_tokens=[dict(id=3, content="image", special=True)],
                ),
            )
            (p / "chat_template.jinja").write_text("base")
        check_initialization(base, model)
        for name, field, value in [
            ("config.json", "image_token_id", 2),
            ("tokenizer_config.json", "pad_token", "other"),
            ("tokenizer.json", "added_tokens", [dict(id=2, content="image", special=True)]),
            ("tokenizer.json", "model", dict(vocab={"B": 1, "A": 2}, merges=["A B"])),
        ]:
            with self.subTest(field=field):
                path = model / name
                initial = json.loads(path.read_bytes())
                save(path, {**initial, field: value})
                with self.assertRaises(ValueError):
                    check_initialization(base, model)
                save(path, initial)
        (model / "chat_template.jinja").write_text("unrecognized")
        with self.assertRaisesRegex(ValueError, "template"):
            check_initialization(base, model)


if __name__ == "__main__":
    unittest.main()
