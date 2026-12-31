"""CPU-only integrity tests. All media and miniature plans here are synthetic."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import tarfile
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from data_process.plan import rate
from dataset import _frozen_images as images
from dataset import frozen, verify


class FrozenPlanTest(unittest.TestCase):
    def setUp(self):
        self.meta = {
            str(i): dict(n=32, images=8, tokens=150, labels=32, kind="policy", part="visual", phase=1)
            for i in (1, 2)
        }
        self.plan = {
            "source": "example",
            "steps": [
                dict(
                    step=1,
                    stage=1,
                    lr=rate("visual", 1, 1),
                    merger_lr=rate("visual", 1, 1) / 2,
                    answers=64,
                    tokens=300,
                    labels=64,
                    image_slots=16,
                    counts={"policy": 64},
                    microbatches=[["2"], ["1"]],
                )
            ],
        }

    def check(self):
        with patch.dict(frozen.COUNTS, visual=(2, 1, 16)):
            return frozen.validate_plan("visual", self.plan, self.meta, "example")

    def test_keeps_microbatch_order(self):
        self.assertEqual(list(self.check()), ["2", "1"])

    def test_rejects_duplicate_and_changed_lr(self):
        step = self.plan["steps"][0]
        step["merger_lr"] *= 2
        with self.assertRaisesRegex(ValueError, "merger_lr"):
            self.check()
        step["merger_lr"] = step["lr"] / 2
        step["microbatches"] = [["1", "1"]]
        with self.assertRaisesRegex(ValueError, "repeats"):
            self.check()

    def test_rejects_wrong_source_and_counts(self):
        self.plan["source"] = "other"
        with self.assertRaisesRegex(ValueError, "another JSONL"):
            self.check()
        self.plan["source"] = "example"
        self.meta["2"]["labels"] -= 1
        with self.assertRaisesRegex(ValueError, "totals"):
            self.check()

    def test_existing_data_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            dataset = path / "source"
            dataset.mkdir()
            tokenizer = path / "tokenizer.json"
            tokenizer.write_bytes(b"{}")
            work = path / "job"
            old = work / "data/export"
            old.mkdir(parents=True)
            (old / "preserve").write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "existing"):
                frozen.import_course(dataset, tokenizer, work)
            self.assertEqual((old / "preserve").read_bytes(), b"keep")

    @patch.object(images, "SHARDS", ())
    def test_rejects_invalid_checksum_records(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "example").write_bytes(b"test")
            line = hashlib.sha256(b"test").hexdigest() + "  example\n"
            for manifest in (
                line + line,
                line.replace("example", "../example"),
                line.replace("  ", " "),
            ):
                (root / "SHA256SUMS").write_text(manifest)
                with self.assertRaises(ValueError):
                    images.verify_files(root, ["example"], True)
            (root / "SHA256SUMS").write_text(line)
            with patch.object(verify, "TRAINING", {"example": line[:64]}):
                images.verify_files(root, ["example"], True)
            (root / "example").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                images.verify_files(root, ["example"], True)


class FrozenMediaTest(unittest.TestCase):
    def setUp(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Requires Pillow")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        self.shard = "images/images-000.tar"
        self.payload = {}
        for color in ((1, 2, 3), (4, 5, 6)):
            image = Image.new("RGB", (512, 512), color)
            key = hashlib.sha256(image.tobytes()).hexdigest()
            blob = BytesIO()
            image.save(blob, format="PNG")
            self.payload["images/" + key + ".png"] = blob.getvalue()
        self.names = list(reversed(sorted(self.payload)))
        (self.root / "images/images.json").write_text(json.dumps(self.names))
        with gzip.open(self.root / "images/image-index.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["rgb_sha256", "stage", "shard", "index_in_shard"])
            for i, name in enumerate(sorted(self.names)):
                writer.writerow([Path(name).stem, "sft", Path(self.shard).name, i])
        with patch.object(images, "N_IMAGES", 2), patch.object(images, "SHARDS", (self.shard,)):
            names, self.catalog, _ = images.image_catalog(self.root)
        self.assertEqual(names, self.names)

    def install(self, entries):
        path = self.root / self.shard
        with tarfile.open(path, mode="w") as stream:
            for name, blob in entries:
                entry = tarfile.TarInfo(name)
                entry.size = len(blob)
                stream.addfile(entry, BytesIO(blob))
        return images.install_images(
            self.root, self.root / "output", self.catalog, {self.shard: frozen.digest(path)}
        )

    def test_shard_order_need_not_equal_cache_order(self):
        self.assertEqual(self.install(sorted(self.payload.items())), 2)
        for path, data in self.payload.items():
            self.assertEqual((self.root / "output" / Path(path).name).read_bytes(), data)

    def test_rejects_renamed_image(self):
        first, second = sorted(self.names)
        with self.assertRaisesRegex(ValueError, "RGB digest"):
            self.install([(first, self.payload[second])])

    def test_rejects_duplicate_members(self):
        first = sorted(self.names)[0]
        with self.assertRaisesRegex(ValueError, "duplicate archive"):
            self.install([(first, self.payload[first])] * 2)

    def test_rejects_traversal(self):
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.install([("../unsafe.png", self.payload[self.names[0]])])
        self.assertFalse((self.root / "unsafe.png").exists())

    def test_rejects_missing_frame(self):
        with self.assertRaisesRegex(ValueError, "Incomplete archive"):
            self.install(sorted(self.payload.items())[:1])

    def test_rejects_duplicate_cache_names(self):
        (self.root / "images/images.json").write_text(json.dumps([self.names[0]] * 2))
        with patch.object(images, "N_IMAGES", 2):
            with self.assertRaisesRegex(ValueError, "duplicate RGB"):
                images.image_catalog(self.root)

    def test_rejects_wrong_shard_order(self):
        with self.assertRaisesRegex(ValueError, "member order"):
            self.install([(n, self.payload[n]) for n in self.names])

    def test_concurrent_shards_preserve_images(self):
        checksums = {}
        catalog = {}
        for i, (name, blob) in enumerate(self.payload.items()):
            shard = f"images/images-{i:03d}.tar"
            path = self.root / shard
            with tarfile.open(path, mode="w") as stream:
                entry = tarfile.TarInfo(Path(name).name)
                entry.size = len(blob)
                stream.addfile(entry, BytesIO(blob))
            checksums[shard] = frozen.digest(path)
            catalog[shard] = {name: 0}
        output = self.root / "parallel"
        self.assertEqual(images.install_images(self.root, output, catalog, checksums, workers=2), 2)
        for name, blob in self.payload.items():
            self.assertEqual((output / Path(name).name).read_bytes(), blob)
