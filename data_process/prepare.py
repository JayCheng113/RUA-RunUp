"""Turn selected dialogues into a fresh, checked CPU workspace without using a GPU."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from .plan import make_plan
from .tokenize import TEMPLATE, assets, encode, paths

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compact(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (compact(obj) + "\n").encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def documents(path):
    with path.open(encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                yield json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {path.name}:{line_no}") from exc


def language(path, folder, tools):
    folder.mkdir(parents=True)
    raw = folder / "language.jsonl"
    masked = folder / "language.masked.jsonl.gz"
    keys = set()
    batches = []
    kinds = Counter()
    with (
        raw.open("w", encoding="utf8") as output,
        masked.open("wb") as blob,
        gzip.GzipFile(filename="", fileobj=blob, mode="wb", mtime=0) as tokens,
    ):
        for doc in documents(path):
            sid = doc["sample_id"]
            step = doc["step"]
            if sid in keys or list(paths(doc)):
                raise ValueError(f"Duplicate or non-text example {sid}")
            keys.add(sid)
            if step == len(batches) + 1:
                batches.append(dict(step=step, input_tokens=0, supervised_tokens=0, actions=0))
            if not batches or step != len(batches):
                raise ValueError("Language updates must be consecutive from step 1")
            arrays = encode(doc, tools, {})
            if len(doc["types"]) != len(arrays["spans"]) or len(arrays["input_ids"]) > 8192:
                raise ValueError("Invalid language targets or context length")
            kinds.update(doc["types"])
            batch = batches[-1]
            batch["actions"] += len(arrays["spans"])
            batch["input_tokens"] += len(arrays["input_ids"])
            batch["supervised_tokens"] += int((arrays["labels"] != -100).sum())
            record = {k: doc[k] for k in ("sample_id", "step", "types")}
            record.update({k: arrays[k].tolist() for k in ("input_ids", "labels")})
            output.write(compact(doc) + "\n")
            tokens.write((compact(record) + "\n").encode())
    if not batches:
        raise ValueError("Empty language dataset")
    save(
        folder / "language.json",
        dict(
            files={x.name: digest(x) for x in (raw, masked)},
            batches=batches,
            kinds=dict(kinds),
        ),
    )
    return len(batches)


def stage_image(name, source, target):
    """Verify RGB bytes, then link the source PNG or copy it across filesystems."""
    import shutil

    from PIL import Image

    if not re.fullmatch(r"images/[0-9a-f]{64}\.png", name):
        raise ValueError("Use images/<sha256 of decoded RGB bytes>.png")
    filename = Path(name).name
    roots = [source] if isinstance(source, Path) else source
    owner = next((d for d in roots if (d / filename).is_file()), None)
    if not owner:
        raise FileNotFoundError(filename)
    src = (owner / filename).resolve(strict=True)
    if not src.is_relative_to(owner.resolve()):
        raise ValueError("Image source escaped the input directory")
    with Image.open(src) as image:
        if image.format != "PNG" or image.size != (512, 512):
            raise ValueError(f"Expected a 512 by 512 PNG: {filename}")
        if hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() != Path(filename).stem:
            raise ValueError(f"Image digest mismatch: {filename}")
    dest = target / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


def multimodal(inputs, images, base, tools, capacity, seed, strict, disjoint=False):
    import numpy as np

    export = base / "data/export"
    cache = base / "cache/tokens"
    plans = base / "data/plans"
    for folder in (export, cache / "rows", plans):
        folder.mkdir(parents=True)
    by_id = {}
    offsets = {}
    image_index = {}
    manifest = {}
    summary = {}
    stage_images = {}
    for stage, path in inputs.items():
        stage_images[stage] = set()
        rows = []
        destination = export / (stage + ".jsonl")
        with destination.open("w", encoding="utf8") as output:
            for doc in documents(path):
                key = doc["id"]
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key) or key in by_id:
                    raise ValueError(f"Invalid or repeated document ID {key!r}")
                if doc.get("part", stage) != stage:
                    raise ValueError(f"Stage mismatch for {key}")
                media = list(paths(doc))
                if not media:
                    raise ValueError(f"Missing images for {key}")
                stage_images[stage].update(media)
                for name in media:
                    if name not in image_index:
                        stage_image(name, images, export)
                        image_index[name] = len(image_index)
                arrays = encode(doc, tools, image_index)
                spans = arrays["spans"]
                n = len(spans)
                total = len(arrays["input_ids"])
                if n != doc.get("n", n) or total > 32768:
                    raise ValueError(f"Check mask or split the long dialogue {key} ({total} tokens)")
                offsets[key] = spans[:, 1:].tolist()
                row = {
                    k: doc[k]
                    for k in (
                        "src",
                        "suite",
                        "kind",
                        "group",
                        "unit_id",
                        "sid",
                        "offset",
                    )
                    if k in doc
                }
                row.update(
                    id=key,
                    n=n,
                    tokens=total,
                    labels=int((arrays["labels"] != -100).sum()),
                    images=len(media),
                    part=stage,
                    phase=int(doc.get("phase", 1)),
                )
                row.setdefault("kind", "main" if stage == "sft" else "policy")
                if stage == "visual":
                    row.pop("src", None)
                name = cache / "rows" / (key + ".npz")
                np.savez(name, **arrays)
                manifest[key] = digest(name)
                rows.append(row)
                by_id[key] = row
                output.write(compact(doc) + "\n")
        plan = make_plan(rows, stage, digest(destination), capacity, seed, strict)
        save(plans / (stage + "_batches.json"), plan)
        sizes = Counter(r["answers"] for r in plan["steps"])
        summary[stage] = dict(updates=len(plan["steps"]), answer_histogram=dict(sizes), docs=len(rows))
    lengths = "".join(compact(row) + "\n" for row in by_id.values())
    for folder in (plans, export):
        (folder / "lengths.jsonl").write_text(lengths, encoding="utf-8")
    save(plans / "positions.json.gz", offsets)
    save(cache / "images.json", list(image_index))
    save(cache / "manifest.json", manifest)
    save(cache / "rows.json", by_id)
    save(base / "cache/vision/index.json", [Path(name).stem for name in image_index])
    summary["distinct_images"] = len(image_index)
    shared = stage_images.get("sft", set()) & stage_images.get("visual", set())
    summary["shared_visual_sft_images"] = len(shared)
    if disjoint and shared:
        raise ValueError(f"Found {len(shared)} shared frames between visual and SFT streams")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--work-dir",
        type=Path,
        default=os.getenv("WORK_DIR") or ROOT.parent / "runup-work",
    )
    p.add_argument(
        "--require-disjoint",
        action="store_true",
        help="Reject RGB overlap between visual and SFT documents.",
    )
    p.add_argument("--images", type=Path, nargs="+", help="Directories of hash-named RGB PNGs")
    for part in ("language", "visual", "sft", "tokenizer"):
        p.add_argument("--" + part, type=Path)
    p.add_argument("--answers-per-step", type=int, default=64)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any multimodal update is not full.",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    inputs = {k: getattr(args, k) for k in ("visual", "sft") if getattr(args, k)}
    if not inputs and not args.language:
        p.error("Supply at least one selected stream")
    if inputs and not args.images:
        p.error("Supply --images with the directory containing the hash-named PNG files")
    work = args.work_dir.expanduser().resolve()
    if work.is_relative_to(ROOT):
        p.error("Use a workspace outside the code checkout")
    if args.answers_per_step < 1:
        p.error("Expected positive --answers-per-step")
    tokenizer = (
        args.tokenizer or Path(os.getenv("BASE_MODEL") or work / "models/Qwen3.5-4B") / "tokenizer.json"
    )
    tools = assets(tokenizer)
    work.mkdir(exist_ok=True, parents=True)
    targets = []
    if args.language:
        targets.append("data/language")
    if inputs:
        targets.extend(("data/export", "data/plans", "cache/tokens", "cache/vision"))
    for name in targets:
        dest = work / name
        if dest.exists() or dest.is_symlink() or not dest.resolve().is_relative_to(work):
            p.error(f"Use a fresh workspace. Cannot install {dest}.")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        base = Path(tmp)
        summary = dict(tokenizer_sha256=digest(tokenizer), template_sha256=digest(TEMPLATE))
        if args.language:
            summary["language_updates"] = language(args.language, base / "data/language", tools)
        if inputs:
            summary.update(
                multimodal(
                    inputs,
                    args.images,
                    base,
                    tools,
                    args.answers_per_step,
                    args.seed,
                    args.strict,
                    args.require_disjoint,
                )
            )
        save(
            base / ("data/plans/preparation.json" if inputs else "data/language/preparation.json"),
            summary,
        )
        for name in targets:
            dest = work / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            (base / name).rename(dest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
