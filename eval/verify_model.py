"""Verify one local RunUp-4B release without importing ML libraries."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from .protocol import CONFIG, sha

WEIGHTS = "model.safetensors"
EMBEDDING = "model.language_model.embed_tokens.weight"
HEAD = "lm_head.weight"
TEMPLATE = "turborua/models/qwen3_5/chat_template.jinja"
FILES = {
    WEIGHTS,
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def check_object(obj, name, **expected):
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object for {name}")
    for key, value in expected.items():
        if obj.get(key) != value:
            raise ValueError(f"Unexpected {name}.{key}, expected {value!r}")


def manifest(root):
    """Accept sha256sum text or binary mode, including a leading ./."""
    sums = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](?:\./)?(.+)", line)
        if not match:
            raise ValueError("Malformed SHA256SUMS entry")
        digest, name = match.groups()
        if (
            name == "SHA256SUMS"
            or "\\" in name
            or any(part in {"", ".", ".."} for part in name.split("/"))
        ):
            raise ValueError(f"Unsafe SHA256SUMS entry {name}")
        if name in sums:
            raise ValueError(f"Duplicate SHA256SUMS entry {name}")
        if not (root / name).is_file():
            raise ValueError(f"Missing file {name}")
        sums[name] = digest.lower()
    if FILES - sums.keys():
        raise ValueError(f"Missing inference files in SHA256SUMS: {sorted(FILES - sums.keys())}")
    for file in root.iterdir():
        if file.name not in FILES and file.suffix in {
            ".safetensors",
            ".bin",
            ".pt",
            ".pth",
            ".py",
            ".jinja",
            ".model",
            ".json",
            ".pkl",
            ".msgpack",
        }:
            raise ValueError(f"Unexpected model file {file.name}")
    return sums


def check_config(root):
    def read(name):
        obj = json.loads((root / name).read_bytes(), object_pairs_hook=unique)
        check_object(obj, name)
        if "auto_map" in obj:
            raise ValueError(f"Unexpected custom code mapping in {name}")
        return obj

    cfg = read("config.json")
    check_object(
        cfg,
        "config",
        model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"],
        tie_word_embeddings=True,
        dtype="bfloat16",
        eos_token_id=248046,
        pad_token_id=248044,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        image_token_id=248056,
        video_token_id=248057,
    )
    check_object(
        cfg.get("text_config"),
        "text_config",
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
        vocab_size=248320,
        tie_word_embeddings=True,
        max_position_embeddings=262144,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
    )
    check_object(
        cfg.get("vision_config"),
        "vision_config",
        hidden_size=1024,
        intermediate_size=4096,
        depth=24,
        num_heads=16,
        out_hidden_size=2560,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
    )
    processor = read("processor_config.json")
    check_object(processor, "processor", processor_class="Qwen3VLProcessor")
    for key, file in (
        ("image_processor", "preprocessor_config.json"),
        ("video_processor", "video_preprocessor_config.json"),
    ):
        size = (
            {"shortest_edge": 65536, "longest_edge": 16777216}
            if key == "image_processor"
            else {"shortest_edge": 4096, "longest_edge": 25165824}
        )
        for obj in (read(file), processor.get(key)):
            check_object(
                obj,
                key,
                size=size,
                patch_size=16,
                temporal_patch_size=2,
                merge_size=2,
                image_mean=[0.5] * 3,
                image_std=[0.5] * 3,
            )
    token_config = read("tokenizer_config.json")
    check_object(token_config, "tokenizer_config", eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tokens = read("tokenizer.json")
    added = {t["content"]: t["id"] for t in tokens["added_tokens"]}
    for name, token in (
        ("endoftext", 248044),
        ("im_start", 248045),
        ("im_end", 248046),
        ("vision_start", 248053),
        ("vision_end", 248054),
        ("image_pad", 248056),
        ("video_pad", 248057),
    ):
        if added.get(f"<|{name}|>") != token:
            raise ValueError(f"Incompatible tokenizer special token {name}")
    check_object(
        read("generation_config.json"),
        "generation_config",
        eos_token_id=[248046, 248044],
        pad_token_id=248044,
    )


def expected_shapes():
    """The exported Qwen3.5-4B layout, including both copies of the tied table."""
    shapes = {
        EMBEDDING: (248320, 2560),
        HEAD: (248320, 2560),
        "model.language_model.norm.weight": (2560,),
    }

    def affine(prefix, shape):
        shapes[prefix + ".weight"] = shape
        shapes[prefix + ".bias"] = shape[:1]

    for i in range(32):
        layer = f"model.language_model.layers.{i}."
        shapes[layer + "input_layernorm.weight"] = (2560,)
        shapes[layer + "post_attention_layernorm.weight"] = (2560,)
        shapes[layer + "mlp.down_proj.weight"] = (2560, 9216)
        for op in ("up", "gate"):
            shapes[layer + f"mlp.{op}_proj.weight"] = (9216, 2560)
        if i % 4 == 3:
            attn = layer + "self_attn."
            shapes[attn + "q_proj.weight"] = (8192, 2560)
            shapes[attn + "o_proj.weight"] = (2560, 4096)
            for op in ("k", "v"):
                shapes[attn + f"{op}_proj.weight"] = (1024, 2560)
            for op in ("k", "q"):
                shapes[attn + f"{op}_norm.weight"] = (256,)
        else:
            attn = layer + "linear_attn."
            shapes[attn + "in_proj_qkv.weight"] = (8192, 2560)
            shapes[attn + "in_proj_z.weight"] = (4096, 2560)
            shapes[attn + "out_proj.weight"] = (2560, 4096)
            for op in ("a", "b"):
                shapes[attn + f"in_proj_{op}.weight"] = (32, 2560)
            shapes[attn + "conv1d.weight"] = (8192, 1, 4)
            shapes[attn + "norm.weight"] = (128,)
            shapes[attn + "A_log"] = shapes[attn + "dt_bias"] = (32,)

    shapes["model.visual.pos_embed.weight"] = (2304, 1024)
    affine("model.visual.patch_embed.proj", (1024, 3, 2, 16, 16))
    affine("model.visual.merger.norm", (1024,))
    affine("model.visual.merger.linear_fc1", (4096, 4096))
    affine("model.visual.merger.linear_fc2", (2560, 4096))
    for i in range(24):
        block = f"model.visual.blocks.{i}."
        affine(block + "mlp.linear_fc1", (4096, 1024))
        affine(block + "mlp.linear_fc2", (1024, 4096))
        affine(block + "attn.qkv", (3072, 1024))
        affine(block + "attn.proj", (1024, 1024))
        affine(block + "norm1", (1024,))
        affine(block + "norm2", (1024,))
    return shapes


def _tensor_ranges(fp, shapes, *, release):
    size = int.from_bytes(fp.read(8), "little")
    if not 2 <= size <= 16 * 1024**2:
        raise ValueError("Invalid safetensors header length. Check for a Git LFS pointer.")
    header = json.loads(fp.read(size), object_pairs_hook=unique)
    check_object(header, "safetensors header")
    header.pop("__metadata__", None)
    if not header or not header.keys() <= shapes.keys() or (release and header.keys() != shapes.keys()):
        raise ValueError(f"Safetensors keys differ: {sorted(header.keys() ^ shapes.keys())[:5]}")
    layout = []
    for name, entry in header.items():
        shape = shapes[name]
        check_object(entry, name, shape=list(shape))
        dtype = entry.get("dtype")
        width = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
        if not width or (release and dtype != "BF16"):
            raise ValueError(f"Unexpected dtype for {name}: {dtype}")
        start, stop = entry["data_offsets"]
        if type(start) is not int or type(stop) is not int or stop - start != math.prod(shape) * width:
            raise ValueError(f"Invalid byte range for {name}")
        layout.append((start, stop, name))
    layout.sort()
    end = 0
    for start, end_next, name in layout:
        if start != end:
            raise ValueError(f"Gap or overlap at {name}")
        end = end_next
    if fp.seek(0, 2) != 8 + size + end:
        raise ValueError("Safetensors payload length mismatch")
    return size + 8, layout


def tensor_layout(fp):
    shapes = expected_shapes()
    offset, layout = _tensor_ranges(fp, shapes, release=True)
    return offset, layout, sum(map(math.prod, shapes.values())), math.prod(shapes[HEAD])


def check_export_layout(root, parts):
    """Check unsharded and sharded full checkpoints without loading tensors."""
    index = root / "model.safetensors.index.json"
    expected = expected_shapes()
    found = {}
    for path in parts:
        with path.open("rb") as fp:
            _, layout = _tensor_ranges(fp, expected, release=False)
        for _, _, name in layout:
            if name in found:
                raise ValueError(f"Repeated tensor {name}")
            found[name] = path.name
    missing = expected.keys() - found.keys()
    # Transformers may serialize just the embedding when the output weight is tied.
    if missing and not (
        missing == {HEAD}
        and json.loads((root / "config.json").read_bytes()).get("tie_word_embeddings") is True
    ):
        raise ValueError(f"Missing model tensors: {sorted(missing)[:5]}")
    if len(parts) > 1 or index.exists():
        if json.loads(index.read_bytes(), object_pairs_hook=unique)["weight_map"] != found:
            raise ValueError("Shard index mismatch")


def check_weights(path):
    """Hash the entire file and its two embedding copies in one streaming pass."""
    total = hashlib.sha256()
    tied = {}
    with path.open("rb") as fp:
        offset, layout, elements, duplicate = tensor_layout(fp)
        fp.seek(0)
        total.update(fp.read(offset))
        for start, stop, name in layout:
            table = hashlib.sha256() if name in {HEAD, EMBEDDING} else None
            remaining = stop - start
            while remaining:
                chunk = fp.read(min(remaining, 4 * 1024**2))
                if not chunk:
                    raise ValueError(f"Truncated tensor {name}")
                total.update(chunk)
                if table is not None:
                    table.update(chunk)
                remaining -= len(chunk)
            if table is not None:
                tied[name] = table.digest()
    if tied[HEAD] != tied[EMBEDDING]:
        raise ValueError("The tied embedding and output weights differ")
    return dict(
        weight_sha256=total.hexdigest(),
        tensors=len(layout),
        serialized_elements=elements,
        parameters=elements - duplicate,
    )


def verify(root, expected_sha256=None):
    sums = manifest(root)
    if expected_sha256 and expected_sha256.lower() != sums[WEIGHTS]:
        raise ValueError("The weight digest in SHA256SUMS disagrees with the expected digest")
    if sums["chat_template.jinja"] != CONFIG["upstream_sha256"][TEMPLATE]:
        raise ValueError("Expected the pinned TurboRUA chat template")
    for name, digest in sums.items():
        if name != WEIGHTS and sha(root / name) != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    check_config(root)
    result = check_weights(root / WEIGHTS)
    if sums[WEIGHTS] != result["weight_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {WEIGHTS}")
    return dict(verified_files=len(sums), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Local directory containing SHA256SUMS"
    )
    parser.add_argument("--expected-sha256", help="Independently obtained SHA-256 for model.safetensors")
    args = parser.parse_args()
    try:
        result = verify(args.model, args.expected_sha256)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
