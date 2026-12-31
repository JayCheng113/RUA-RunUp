"""Verify the frozen release or import its complete training inputs without resampling."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

from data_process.plan import rate
from data_process.prepare import ROOT, compact, digest, documents, save
from data_process.tokenize import TEMPLATE, assets, encode, paths

from ._frozen_images import image_catalog, install_images, verify_files

# Digests are independent of compression and file names. They cover array values in
# document order, including the assignment of every image slot to its cache row.
ARRAYS = {
    "language": "88c0eacac1757f4450bd0b42ad279f26e8fd1b051ba957b79f01ae3a111c3296",
    "visual": "25fa2cfa52d75d091085b18c3c7309e1cc80d8da04c3bc0c61995224c9670553",
    "sft": "4b6c296ae662b082e53a62778202fd4d53d1af04078f74d5b76bf62ceb10e455",
}
# Document positions and microbatch boundaries, independent of opaque document IDs.
BATCHES = {
    "visual": "5da410d7d57ff9e90bcc656a897507b010be930b628ba19637ef0fbcd52d33fb",
    "sft": "07fa0408e3850d8043fc904e33a9b9bedfd3f401439f7f8a306165ea421d1b36",
}
COUNTS = {"visual": (2146, 64, 7852), "sft": (4498, 1024, 102662)}
INPUTS = (
    "manifest.json",
    "language/language.jsonl",
    "visual/visual.jsonl",
    "visual/train_index.json",
    "visual/units.jsonl",
    "sft/sft.jsonl",
    "sft/order.json",
    "sft/selection.jsonl",
    "sft/recoveries.csv",
    "plans/lengths.jsonl",
    "plans/positions.json.gz",
    "plans/visual_batches.json",
    "plans/sft_batches.json",
    "images/images.json",
    "images/image-index.csv.gz",
)
TARGETS = ("data/language", "data/export", "data/plans", "cache/tokens", "cache/vision")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def accumulate(h, arrays, *, text_only=False):
    """Hash length-prefixed little-endian int32 arrays, without NumPy archive headers."""
    fields = ("input_ids", "labels") if text_only else ("input_ids", "labels", "images", "spans")
    for key in fields:
        values = arrays[key].astype("<i4", copy=False)
        h.update(values.size.to_bytes(8, "little"))
        h.update(values.tobytes())


def language(path, tools, base=None):
    """Re-encode each ordered language dialogue and optionally install its loss mask."""
    seen = set()
    kinds = Counter()
    batches = []
    h = hashlib.sha256()
    output = nullcontext()
    if base:
        target = base / "data/language"
        target.mkdir(parents=True)
        raw = target / "language.jsonl"
        masked = target / "language.masked.jsonl.gz"
        shutil.copyfile(path, raw)
        output = gzip.GzipFile(filename=masked, mode="wb", mtime=0)
    with output as stream:
        for i, row in enumerate(documents(path)):
            sid = row["sample_id"]
            step = i // 7 + 1
            check(
                sid not in seen and row["step"] == step,
                f"Language dialogue order mismatch at line {i + 1}",
            )
            seen.add(sid)
            check(not list(paths(row)), f"Unexpected language media at line {i + 1}")
            arrays = encode(row, tools, {})
            accumulate(h, arrays, text_only=True)
            n = len(arrays["spans"])
            check(
                n == len(row["types"]) == (4, 4, 4, 4, 12, 12, 24)[i % 7],
                f"Invalid language target count at line {i + 1}",
            )
            kinds.update(row["types"])
            if step > len(batches):
                batches.append(dict(step=step, input_tokens=0, supervised_tokens=0, actions=0))
            batch = batches[-1]
            batch["input_tokens"] += len(arrays["input_ids"])
            batch["supervised_tokens"] += int((arrays["labels"] != -100).sum())
            batch["actions"] += n
            if stream:
                record = {k: row[k] for k in ("sample_id", "step", "types")}
                record.update({k: arrays[k].tolist() for k in ("input_ids", "labels")})
                stream.write((compact(record) + "\n").encode())
    check(
        len(seen) == 224 and all(b["actions"] == 64 for b in batches),
        "Expected 32 complete language steps",
    )
    check(
        h.hexdigest() == ARRAYS["language"],
        "Language token or supervision digest differs from the frozen release",
    )
    if base:
        save(
            target / "language.json",
            dict(files={f.name: digest(f) for f in (raw, masked)}, batches=batches, kinds=dict(kinds)),
        )
    return dict(
        docs=len(seen),
        updates=len(batches),
        answers=sum(kinds.values()),
        tokens=sum(b["input_tokens"] for b in batches),
        labels=sum(b["supervised_tokens"] for b in batches),
        arrays_sha256=h.hexdigest(),
    )


def validate_plan(stage, plan, meta, source):
    """Check the frozen schedule directly. Never run the sampling or packing algorithm."""
    check(plan["source"] == source, f"{stage} plan points to another JSONL file")
    count = COUNTS[stage][1]
    check(len(plan["steps"]) == count, f"Expected {count} {stage} steps")
    scheduled = {}
    for i, step in enumerate(plan["steps"], 1):
        tag = f"{stage} step {i}"
        phase = 1 + (i > 32) if stage == "visual" else 1 + (i > 256) + (i > 640)
        check(step["step"] == i and step["stage"] == phase, tag + " phase or number differs")
        expected = rate(stage, i, count)
        for field, value in (("lr", expected), ("merger_lr", expected / 2)):
            check(math.isclose(step[field], value, rel_tol=1e-12), tag + " invalid " + field)
        counts = Counter()
        sums = Counter()
        for batch in step["microbatches"]:
            check(isinstance(batch, list) and batch, tag + " has an empty microbatch")
            sizes = []
            for key in batch:
                check(
                    key not in scheduled and key in meta,
                    tag + " repeats or references an unknown document",
                )
                record = meta[key]
                check(
                    record["phase"] == phase and record["part"] == stage, tag + " mixes phases or stages"
                )
                scheduled[key] = i
                for field in ("n", "tokens", "labels", "images"):
                    sums[field] += record[field]
                for field in ("kind", "src", "suite") if stage == "sft" else ("kind",):
                    counts[record[field]] += record["n"]
                sizes.append(record["tokens"])
            check(
                sum(sizes) <= 86016 and max(sizes) * len(batch) <= 131072,
                tag + " exceeds the packing limit",
            )
        check(sums["n"] == step["answers"] == 64, tag + " must include 64 answers")
        check(
            sums["tokens"] == step["tokens"]
            and sums["labels"] == step["labels"]
            and sums["images"] == step["image_slots"],
            tag + " totals differ",
        )
        check(dict(counts) == step["counts"], tag + " sampling counts differ")
    check(
        set(scheduled) == {k for k, r in meta.items() if r["part"] == stage},
        stage + " plan is incomplete",
    )
    return scheduled


def check_visual(path, meta, scheduled):
    index = json.loads((path / "train_index.json").read_bytes())
    check(set(index) == set(scheduled), "Visual index does not cover the scheduled documents")
    seen = set()
    families = set()
    paired = 0
    for unit in documents(path / "units.jsonl"):
        ids = unit["ids"]
        check(len(ids) == (2 if unit["kind"] == "feedback" else 1), "Unexpected visual unit size")
        check(all(k in scheduled for k in ids), "Unknown visual document")
        check(len({scheduled[k] for k in ids}) == 1, "Visual pair is split across updates")
        paired += int(len(ids) == 2)
        if len(ids) == 2:
            check(
                index[ids[0]]["pair"] and index[ids[0]]["pair"] == index[ids[1]]["pair"],
                "Feedback comparison ID mismatch",
            )
        groups = set()
        for key in ids:
            record = meta[key]
            info = index[key]
            targets = info["targets"]
            check(key not in seen, "Repeated visual document")
            seen.add(key)
            check(record["phase"] == unit["phase"] == info["phase"], "Visual phase mismatch")
            check(
                len(targets) == record["n"]
                and all(t["kind"] == record["kind"] == unit["kind"] for t in targets),
                "Visual target mismatch",
            )
            groups.update(t["family"] for t in targets)
        check(len(groups) == 1, "Visual unit mixes scene families")
        slot = (scheduled[ids[0]], next(iter(groups)))
        check(slot not in families, "Repeated visual family within an update")
        families.add(slot)
    check(seen == set(index) and paired == 157, "Incomplete visual unit list")
    return paired


def check_sft(order, meta, scheduled, turns):
    """Match each loss position to the original zero-based turn in its replay."""
    check(len(order) == 4472 and set(turns) == set(range(len(order))), "Incomplete SFT order")
    windows = defaultdict(list)
    for key, step in scheduled.items():
        row = meta[key]
        src = order[row["ix"]]
        check(
            (row["suite"], row["src"], row["kind"], row["phase"])
            == (src["suite"], src["source"], src["kind"], src["p"]),
            "SFT source or phase mismatch",
        )
        windows[row["ix"]].append((step, row["offset"]))
    primary = {}
    review = set()
    for i, unit in enumerate(order):
        check(
            sorted(turns[i]) == unit["turns"] and len(turns[i]) == unit["n"],
            "SFT window loss positions differ",
        )
        ordered = windows[i]
        check(
            ordered[0][1] == 0 and ordered == sorted(ordered, key=lambda q: q[1]), "SFT windows reversed"
        )
        sid = unit["sid"]
        if unit["kind"] == "main":
            check(sid not in primary, "Duplicate primary SFT trajectory")
            primary[sid] = (unit["p"], set(unit["turns"]))
        else:
            check(
                unit["kind"] == "bonus" and sid in primary and sid not in review, "Unexpected SFT review"
            )
            p, indices = primary[sid]
            check(
                p < unit["p"] and set(unit["turns"]) <= indices,
                "Review precedes or alters primary supervision",
            )
            review.add(sid)
    check(len(primary) == 3577 and len(review) == 895, "Unexpected primary or review count")
    return len(primary)


def multimodal(root, images, tools, base=None, *, stages):
    import numpy as np

    plans = root / "plans"
    meta = {}
    for r in documents(plans / "lengths.jsonl"):
        key = r["id"]
        check(
            re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", key) and key not in meta,
            "Invalid or repeated document ID",
        )
        meta[key] = r
    with gzip.open(plans / "positions.json.gz", "rt") as f:
        offsets = json.load(f)
    check(
        len(meta) == 6644 and set(offsets) == set(meta),
        "Expected one set of token spans for each document",
    )
    image_index = {v: i for i, v in enumerate(images)}
    used = set()
    manifest = {}
    turns = defaultdict(list)
    report = {}
    if base:
        cache = base / "cache/tokens"
        (cache / "rows").mkdir(parents=True)
        export = base / "data/export"
        export.mkdir(parents=True)
        (base / "data/plans").mkdir()
        for rel in INPUTS:
            if rel.startswith("plans/"):
                shutil.copyfile(root / rel, base / "data" / rel)
        shutil.copyfile(plans / "lengths.jsonl", export / "lengths.jsonl")
    for stage, (count, updates, n_images) in COUNTS.items():
        source = root / stage / (stage + ".jsonl")
        plan = json.loads((plans / (stage + "_batches.json")).read_bytes())
        scheduled = validate_plan(stage, plan, meta, digest(source))
        ordered = [k for k, r in meta.items() if r["part"] == stage]
        check(len(ordered) == count, stage + " document count differs")
        indices = {k: i for i, k in enumerate(ordered)}
        batches = [
            [[indices[k] for k in micro] for micro in step["microbatches"]] for step in plan["steps"]
        ]
        check(
            hashlib.sha256(compact(batches).encode()).hexdigest() == BATCHES[stage],
            stage + " update order differs",
        )
        seen = set()
        referenced = set()
        h = hashlib.sha256()
        for i, doc in enumerate(documents(source)):
            key = doc["id"]
            check(
                i < len(ordered) and key == ordered[i], f"{stage} document order differs at row {i + 1}"
            )
            seen.add(key)
            media = list(paths(doc))
            check(
                media and all(name in image_index for name in media),
                f"{stage} unknown image at row {i + 1}",
            )
            referenced.update(media)
            arrays = encode(doc, tools, image_index)
            accumulate(h, arrays)
            r = meta[key]
            tokens = len(arrays["input_ids"])
            spans = arrays["spans"]
            totals = (tokens, int((arrays["labels"] != -100).sum()), len(media), len(spans))
            check(
                tokens <= 32768 and totals == (r["tokens"], r["labels"], r["images"], r["n"]),
                f"{stage} token or image counts differ at row {i + 1}",
            )
            check(
                spans[:, 1:].tolist() == offsets[key]
                and spans[:, 0].tolist() == doc["loss_message_indices"],
                f"{stage} label offsets differ at row {i + 1}",
            )
            if stage == "sft":
                turns[r["ix"]].extend(r["offset"] + j // 2 - 1 for j in doc["loss_message_indices"])
            if base:
                file = cache / "rows" / (key + ".npz")
                np.savez(file, **arrays)
                manifest[key] = digest(file)
        check(seen == set(ordered), stage + " missing documents")
        check(
            h.hexdigest() == ARRAYS[stage],
            stage + " tokens, labels, image indices or spans differ from the frozen release",
        )
        check(
            len(referenced) == n_images and not used & referenced and referenced == stages[stage],
            stage + " image coverage or cross-stage overlap differs",
        )
        used.update(referenced)
        report[stage] = dict(
            docs=count,
            updates=updates,
            answers=updates * 64,
            distinct_images=n_images,
            tokens=sum(meta[k]["tokens"] for k in ordered),
            labels=sum(meta[k]["labels"] for k in ordered),
            arrays_sha256=h.hexdigest(),
            batch_order_sha256=BATCHES[stage],
        )
        if stage == "visual":
            report[stage]["feedback_pairs"] = check_visual(root / "visual", meta, scheduled)
        else:
            order = json.loads((root / "sft/order.json").read_bytes())
            report[stage]["primary_trajectories"] = check_sft(order, meta, scheduled, turns)
        if base:
            shutil.copyfile(source, export / source.name)
    check(used == set(images), "Unreferenced images in cache order")
    if base:
        shutil.copyfile(root / "images/images.json", cache / "images.json")
        save(cache / "manifest.json", manifest)
        save(cache / "rows.json", meta)
        save(base / "cache/vision/index.json", [Path(name).stem for name in images])
    return report


def import_course(root, tokenizer, work=None, *, metadata_only=False, workers=6):
    root = Path(root).expanduser().resolve(strict=True)
    tokenizer = Path(tokenizer).expanduser().resolve(strict=True)
    if not metadata_only:
        if work is None:
            raise ValueError("Supply --work-dir for a full installation")
        work = Path(work).expanduser().resolve()
        check(
            not work.is_relative_to(ROOT) and not work.is_relative_to(root),
            "Choose a workspace outside the dataset and checkout",
        )
        for name in TARGETS:
            dest = work / name
            check(
                not dest.exists() and not dest.is_symlink() and dest.resolve() == dest,
                f"Refusing existing or redirected target {dest}",
            )
    check(workers > 0, "Image workers must be positive")
    checksums = verify_files(root, INPUTS, metadata_only)
    images, catalog, stages = image_catalog(root)
    tools = assets(tokenizer)
    result = dict(
        mode="metadata-only" if metadata_only else "installed",
        checksums_sha256=digest(root / "SHA256SUMS"),
        tokenizer_sha256=digest(tokenizer),
        template_sha256=digest(TEMPLATE),
        distinct_images=len(images),
        shared_visual_sft_images=0,
        pixels_verified=0,
    )
    release = json.loads((root / "manifest.json").read_bytes())
    check(
        result["tokenizer_sha256"] == release["base_tokenizer_sha256"],
        "Tokenizer file differs from the release",
    )
    check(
        result["template_sha256"] == release["template_sha256"], "Chat template differs from the release"
    )
    check(
        release["images"]["unique"] == len(images) and release["images"]["shards"] == len(catalog),
        "Image inventory differs",
    )
    if not metadata_only:
        work.mkdir(exist_ok=True, parents=True)
    with nullcontext() if metadata_only else tempfile.TemporaryDirectory(dir=work) as temp:
        base = None if temp is None else Path(temp)
        result["language"] = language(root / "language/language.jsonl", tools, base)
        result["language_updates"] = result["language"]["updates"]
        result.update(multimodal(root, images, tools, base, stages=stages))
        if base:
            result["pixels_verified"] = install_images(
                root, base / "data/export/images", catalog, checksums, workers
            )
            check(result["pixels_verified"] == len(images), "Image count differs from the catalog")
            save(base / "data/plans/preparation.json", result)
            installed = []
            try:
                for target in TARGETS:
                    dest = work / target
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    check(
                        not dest.exists() and not dest.is_symlink() and dest.resolve() == dest,
                        f"Cannot publish {dest}",
                    )
                    (base / target).rename(dest)
                    installed.append(target)
            except BaseException:
                for target in reversed(installed):
                    (work / target).rename(base / target)
                raise
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", type=Path, required=True, help="Local dataset directory containing SHA256SUMS"
    )
    p.add_argument("--work-dir", type=Path, default=os.getenv("WORK_DIR"))
    p.add_argument("--tokenizer", type=Path, required=True, help="Qwen3.5-4B tokenizer.json")
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="Re-encode all labels and verify plans without opening image shards or writing any files",
    )
    p.add_argument("--workers", type=int, default=6, help="Parallel CPU shard readers (default 6)")
    args = p.parse_args(argv)
    try:
        result = import_course(
            args.dataset,
            args.tokenizer,
            args.work_dir,
            metadata_only=args.metadata_only,
            workers=args.workers,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
