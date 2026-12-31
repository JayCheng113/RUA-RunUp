"""Configuration, data paths, plan order and resumable run fingerprints."""

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

if not __debug__:
    raise RuntimeError("The runtime checks require Python assertions. Remove -O or PYTHONOPTIMIZE.")

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.getenv("WORK_DIR") or REPO.parent / "runup-work").expanduser().resolve()
PLANS = WORK / "data/plans"
LANG = WORK / "data/language"
EX = WORK / "data/export"
CACHE = WORK / "cache/tokens"
FEATURES = WORK / "cache/vision"
SRC = REPO / "third_party/TurboRUA"
RUNS = WORK / "runs"
BASE = Path(os.getenv("BASE_MODEL") or WORK / "models/Qwen3.5-4B").expanduser().resolve()
CONFIG = REPO / "train/configs/recipe.json"
FEATURE_BYTES = 1024 * 1024 * 2


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def match(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Checksum mismatch for {path}")


cfg = load(CONFIG)
RANKS = cfg["world_size"]
assert RANKS == 8, "The sequence-parallel implementation uses eight ranks"
SOURCE_FILES = (
    "sft/config.yaml",
    "sft/zero2.py",
    "sft/zero2.json",
    "sft/dataset.py",
    "sft/episodes.py",
    "sft/sequence_parallel.py",
    "models/qwen3_5/chat_template.jinja",
)


def check_source():
    for name in SOURCE_FILES:
        path = SRC / "turborua" / name
        if not path.is_file():
            raise FileNotFoundError(path)


def check_model(path):
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    if not any(
        (path / name).is_file() for name in ("processor_config.json", "preprocessor_config.json")
    ):
        raise FileNotFoundError(f"Missing processor configuration in {path}")
    index = path / "model.safetensors.index.json"
    names = set(load(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    assert names and all(Path(name).name == name and (path / name).stat().st_size > 0 for name in names)


def encoder_digest(module):
    """Include all frozen layers and exclude the trainable merger."""
    import torch

    h = hashlib.sha256()
    for name, param in module.state_dict().items():
        if not name.startswith("merger."):
            h.update(name.encode())
            h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def check_vis(module):
    assert encoder_digest(module) == load(FEATURES / "checked0.json")["encoder"], (
        "Rebuild features for this encoder"
    )


def plan_file(stage):
    return PLANS / ("visual_batches.json" if stage == "visual" else "sft_batches.json")


@lru_cache(None)
def plan(name):
    assert name in ("sft", "visual")
    obj = load(plan_file(name))
    if not obj["steps"]:
        raise ValueError(f"No training updates in {plan_file(name)}")
    return obj


def end_step(stage):
    """Use real plans when present, or the reference sizes for dry runs only."""
    if stage == "features":
        return 0
    if stage == "language":
        path = LANG / "language.json"
        return len(load(path)["batches"]) if path.is_file() else cfg["language_updates"]
    if stage == "visual":
        return len(plan(stage)["steps"]) if plan_file(stage).is_file() else cfg["visual_updates"]
    assert stage == "visual_sft"
    n = len(plan("sft")["steps"]) if plan_file(stage).is_file() else cfg["sft_updates_per_epoch"]
    return math.ceil(cfg["sft_epochs"] * n)


def checkpoints(stage, start, stop):
    return sorted({i for i in cfg["save_steps"][stage] if start < i <= stop} | {stop})


def reference_rate(stage, i):
    """One-based paper schedule used for configuration previews."""
    from data_process.plan import rate

    if stage == "visual":
        return rate("visual", i, cfg["visual_updates"])
    n = cfg["sft_updates_per_epoch"]
    return rate("sft", i, n) if i <= n else cfg["continuation_lr"]


def available_plans():
    return [k for k in ("visual", "sft") if plan_file(k).is_file()]


def select(stage, step):
    """Repeat the same SFT plan, with a constant rate after the first pass."""
    assert stage in ("visual", "visual_sft")
    name = "visual" if stage == "visual" else "sft"
    rows = plan(name)["steps"]
    n = len(rows)
    assert 1 <= step <= (n if name == "visual" else math.ceil(cfg["sft_epochs"] * n))
    k = (step - 1) % n + 1
    row = dict(rows[k - 1], train_stage=name, plan=k, step=step)
    if step > n:
        row.update(lr=cfg["continuation_lr"], merger_lr=cfg["continuation_lr"] / 2)
    return row


def keep_layers(stage, step):
    if stage == "visual" or step <= 256:
        return 0
    row = select(stage, step)
    return min(
        cfg["retained_layers"], 8 if row["tokens"] > 56000 or len(row["microbatches"]) > 1 else 24
    )


def run_path(stage):
    return RUNS / ("midtrain" if stage in ("language", "visual") else "sft") / stage


def model_path(stage):
    if stage in ("language", "features"):
        return BASE
    custom = os.environ.get("RUNUP_INIT_MODEL")
    if custom:
        return Path(custom).expanduser().resolve()
    parent = "visual" if stage == "visual_sft" else "language"
    return run_path(parent) / "ckpt" / f"checkpoint-{end_step(parent)}"


def feature_parts():
    return [(FEATURES / "index.json", FEATURES)]


def check_feature_shard(folder, rank, encoder, index_sha, count):
    """The rank binds an ordered slice of the image list to a BF16 byte stream."""
    receipt = folder / f"checked{rank}.json"
    shard = folder / f"v{rank}.bin"
    stamp = load(receipt)
    if not stamp.get("shard_sha256"):
        raise ValueError(
            f"Unverifiable legacy cache receipt {receipt}. Archive this receipt and its "
            f"corresponding {shard.name}, then run feature extraction again."
        )
    expected = dict(rank=rank, encoder=encoder, sha=index_sha, num=count)
    if any(stamp.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Feature rank, encoder, image order or count mismatch in {receipt}")
    if not shard.is_file() or shard.stat().st_size != count * FEATURE_BYTES:
        raise ValueError(f"Incomplete feature shard {shard}")
    match(shard, stamp["shard_sha256"])


def check_features():
    source = FEATURES / "index.json"
    digest = sha(source)
    index = load(source)
    reference = load(FEATURES / "checked0.json")

    # One pass per launcher, before starting distributed training workers.
    def verify(rank):
        check_feature_shard(FEATURES, rank, reference["encoder"], digest, len(index[rank::RANKS]))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify, range(RANKS)))


def signature():
    """Fingerprint the local plan and encoder, independent of the workspace location."""
    files = [
        CONFIG,
        CACHE / "manifest.json",
        CACHE / "images.json",
        FEATURES / "index.json",
        PLANS / "lengths.jsonl",
        PLANS / "positions.json.gz",
        *(plan_file(name) for name in available_plans()),
        BASE / "config.json",
        BASE / "tokenizer_config.json",
    ]
    files.extend(SRC / "turborua" / n for n in SOURCE_FILES)
    files.extend(Path(__file__).with_name(name) for name in ("recipe.py", "multimodal.py", "packed.py"))
    entries = [sha(p) for p in files] + [load(FEATURES / "checked0.json")["encoder"]]
    entries.extend(load(FEATURES / f"checked{rank}.json")["shard_sha256"] for rank in range(RANKS))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def language_signature():
    """The language course can run without images or a multimodal plan."""
    inputs = [
        CONFIG,
        BASE / "config.json",
        BASE / "tokenizer.json",
        Path(__file__).with_name("language.py"),
    ]
    inputs.extend(
        LANG / name for name in ("language.json", "language.jsonl", "language.masked.jsonl.gz")
    )
    return hashlib.sha256(json.dumps([sha(p) for p in inputs]).encode()).hexdigest()
