"""CPU-only checks for the released inference directory and tensor verifier."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval import verify_model as check
from eval.protocol import ROOT, sha


def sample_metadata():
    image = dict(
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        size=dict(shortest_edge=65536, longest_edge=16777216),
    )
    video = dict(image, size=dict(shortest_edge=4096, longest_edge=25165824))
    text = dict(
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=262144,
        vocab_size=248320,
        tie_word_embeddings=True,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
    )
    vision = dict(
        hidden_size=1024,
        intermediate_size=4096,
        depth=24,
        num_heads=16,
        out_hidden_size=2560,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
    )
    ids = dict(
        endoftext=248044,
        im_start=248045,
        im_end=248046,
        vision_start=248053,
        vision_end=248054,
        image_pad=248056,
        video_pad=248057,
    )
    return {
        "config.json": dict(
            model_type="qwen3_5",
            architectures=["Qwen3_5ForConditionalGeneration"],
            dtype="bfloat16",
            eos_token_id=248046,
            pad_token_id=248044,
            tie_word_embeddings=True,
            vision_start_token_id=248053,
            vision_end_token_id=248054,
            image_token_id=248056,
            video_token_id=248057,
            text_config=text,
            vision_config=vision,
        ),
        "tokenizer_config.json": dict(eos_token="<|im_end|>", pad_token="<|endoftext|>"),
        "tokenizer.json": dict(added_tokens=[dict(content=f"<|{k}|>", id=v) for k, v in ids.items()]),
        "processor_config.json": dict(
            processor_class="Qwen3VLProcessor", image_processor=image, video_processor=video
        ),
        "preprocessor_config.json": image,
        "video_preprocessor_config.json": video,
        "generation_config.json": dict(eos_token_id=[248046, 248044], pad_token_id=248044),
    }


class ModelLayout(unittest.TestCase):
    def test_reference_layout(self):
        shapes = check.expected_shapes()
        self.assertEqual(len(shapes), 724)
        self.assertEqual(sum(map(math.prod, shapes.values())), 5174964736)
        self.assertEqual(sum(math.prod(s) for k, s in shapes.items() if k != check.HEAD), 4539265536)
        self.assertEqual(shapes[check.HEAD], shapes[check.EMBEDDING])
        self.assertEqual(shapes["model.visual.patch_embed.proj.weight"], (1024, 3, 2, 16, 16))


class LocalSnapshot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weight = self.root / check.WEIGHTS
        self.sums = self.root / "SHA256SUMS"
        self.metadata = sample_metadata()
        for name, data in self.metadata.items():
            (self.root / name).write_text(json.dumps(data))
        (self.root / "chat_template.jinja").write_bytes(
            (ROOT / "third_party" / "TurboRUA" / check.TEMPLATE).read_bytes()
        )
        (self.root / "README.md").write_text("# Example")
        self.header = {
            k: dict(dtype="BF16", shape=[2, 2], data_offsets=[i * 8, (i + 1) * 8])
            for i, k in enumerate((check.HEAD, check.EMBEDDING))
        }
        stub = patch.object(check, "expected_shapes", return_value={k: (2, 2) for k in self.header})
        stub.start()
        self.addCleanup(stub.stop)
        self.write_weights()

    def write_weights(self, data=b"abcdefgh" * 2):
        text = json.dumps(self.header).encode()
        text += b" " * (-len(text) % 8)
        self.weight.write_bytes(len(text).to_bytes(8, "little") + text + data)
        self.write_sums()

    def write_sums(self):
        self.sums.write_text(
            "".join(f"{sha(p)}  {p.name}\n" for p in sorted(self.root.iterdir()) if p != self.sums)
        )

    def test_complete_release(self):
        expected = sha(self.weight)
        result = check.verify(self.root, expected)
        self.assertEqual(
            result,
            dict(
                verified_files=10, weight_sha256=expected, tensors=2, serialized_elements=8, parameters=4
            ),
        )
        self.sums.write_text(self.sums.read_text().replace("  ", " *./"))
        self.assertEqual(check.verify(self.root), result)
        with self.assertRaisesRegex(ValueError, "expected digest"):
            check.verify(self.root, "0" * 64)

    def test_missing_or_unexpected_file(self):
        (self.root / "adapter_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unexpected model file"):
            check.verify(self.root)
        self.weight.unlink()
        with self.assertRaisesRegex(ValueError, "Missing file"):
            check.verify(self.root)

    def test_manifest(self):
        text = self.sums.read_text()
        for name, data in (
            ("Duplicate", text + text),
            ("Unsafe", text.replace("README.md", "../outside")),
            ("Malformed", "bad\n"),
            (
                "Missing inference",
                "".join(row for row in text.splitlines(True) if check.WEIGHTS not in row),
            ),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                self.sums.write_text(data)
                check.verify(self.root)

    def test_changed_readme_and_template(self):
        (self.root / "README.md").write_text("new")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            check.verify(self.root)
        (self.root / "chat_template.jinja").write_text("different")
        self.write_sums()
        with self.assertRaisesRegex(ValueError, "pinned"):
            check.verify(self.root)

    def test_changed_config_even_with_new_digest(self):
        self.metadata["config.json"]["text_config"]["hidden_size"] = 512
        (self.root / "config.json").write_text(json.dumps(self.metadata["config.json"]))
        self.write_sums()
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            check.verify(self.root)

    def test_changed_weights(self):
        self.weight.write_bytes(self.weight.read_bytes()[:-16] + b"x" * 16)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            check.verify(self.root)
        self.write_weights(b"x" * 15 + b"y")
        with self.assertRaisesRegex(ValueError, "tied embedding"):
            check.verify(self.root)

    def test_bad_tensor_metadata(self):
        for key, value, reason in (
            ("shape", [4, 1], "shape"),
            ("dtype", "F16", "dtype"),
            ("data_offsets", [1, 9], "overlap"),
            ("data_offsets", [8, 15], "byte range"),
        ):
            with (
                self.subTest(key=key, value=value),
                patch.dict(self.header[check.EMBEDDING], {key: value}),
            ):
                self.write_weights()
                with self.assertRaisesRegex(ValueError, reason):
                    check.verify(self.root)

    def test_incomplete_weight_download(self):
        self.write_weights(b"")
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            check.verify(self.root)
        self.weight.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        self.write_sums()
        with self.assertRaisesRegex(ValueError, "Git LFS"):
            check.verify(self.root)


if __name__ == "__main__":
    unittest.main()
