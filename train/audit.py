"""Check frozen answer spans and reproduce the update sequence without torch."""

import argparse
import gzip
import json
import math
from pathlib import Path

from . import language
from .recipe import (
    CACHE,
    EX,
    FEATURES,
    LANG,
    PLANS,
    available_plans,
    check_source,
    end_step,
    load,
    match,
    plan,
    reference_rate,
)


def loss_audit():
    """Evaluate a nonconstant reference loss and the eight packed rank contributions."""
    with gzip.open(PLANS / "positions.json.gz", "rt") as f:
        offsets = json.load(f)
    meta = {r["id"]: r for r in map(json.loads, (PLANS / "lengths.jsonl").read_text().splitlines())}
    assert set(meta) == set(offsets) and meta
    seen = set()
    results = {}
    for stage in available_plans():
        split = empty = 0
        err = 0.0
        steps = plan(stage)["steps"]
        for i, row in enumerate(steps, 1):
            answers = row["answers"]
            assert row["step"] == i and answers > 0 and math.isfinite(row["lr"]) and row["lr"] >= 0
            assert abs(row["merger_lr"] - row["lr"] / 2) < 1e-12
            n = tokens = images = labels = 0
            reference = distributed = 0.0
            for batch in row["microbatches"]:
                total = sum(meta[d]["tokens"] for d in batch)
                assert total <= 86016 and max(meta[d]["tokens"] for d in batch) * len(batch) <= 131072
                size = math.ceil(total / 8)
                pos = 0
                ranks = [0.0] * 8
                for doc in batch:
                    assert isinstance(doc, str) and doc and Path(doc).name == doc
                    assert doc not in seen, "Repeated document in an epoch"
                    seen.add(doc)
                    rec = meta[doc]
                    assert rec["part"] == stage and rec["n"] == len(offsets[doc])
                    assert rec["images"] > 0 and rec["n"] > 0
                    assert sum(b - a for a, b in offsets[doc]) == rec["labels"]
                    previous = 0
                    for left, r in offsets[doc]:
                        assert 0 < left < r <= rec["tokens"] and left >= previous
                        previous = r
                        start, end = pos + left - 1, pos + r - 1
                        labels += r - left
                        n += 1
                        reference += (start + end - 1) / 2 / total / answers
                        first, last = start // size, (end - 1) // size
                        split += first != last
                        for k in range(first, last + 1):
                            a, b = max(k * size, start), min((k + 1) * size, end)
                            ranks[k] += 8 * (b - a) / (r - left) / answers * ((a + b - 1) / 2 / total)
                    pos += rec["tokens"]
                    images += rec["images"]
                distributed += sum(ranks) / 8
                empty += ranks.count(0.0)
                tokens += total
            assert (n, tokens, images, labels) == (answers, row["tokens"], row["image_slots"], row["labels"])
            err = max(err, abs(distributed - reference))
        assert err < 1e-12
        results[stage] = dict(updates=len(steps), split_answers=split, empty_shards=empty, max_error=err)
    assert seen == set(meta)
    return results


def check_inputs():
    """Validate portable token manifests and all image references before launching workers."""
    import re

    check_source()
    assert available_plans(), "No multimodal plans in the workspace"
    for name in available_plans():
        path = EX / (name + ".jsonl")
        if plan(name).get("source"):
            match(path, plan(name)["source"])
        assert path.is_file()
    manifest = load(CACHE / "manifest.json")
    records = list(map(json.loads, (PLANS / "lengths.jsonl").read_bytes().splitlines()))
    assert set(manifest) == {r["id"] for r in records} and len(records) == len(manifest)
    for doc, digest in manifest.items():
        assert Path(doc).name == doc and doc
        match(CACHE / "rows" / (doc + ".npz"), digest)
    indices = load(FEATURES / "index.json")
    assert indices and len(indices) == len(set(indices))
    assert all(re.fullmatch("[a-f0-9]{64}", i) for i in indices)
    assert set(load(CACHE / "images.json")) == {"images/" + i + ".png" for i in indices}
    return dict(tokenized_rows=len(manifest), image_references=len(indices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", action="store_true", help="Check prepared language, plans and token files"
    )
    parser.add_argument("--language", action="store_true", help="Check prepared language only")
    parser.add_argument("--plans", action="store_true", help="Check prepared visual and SFT plans")
    args = parser.parse_args()
    if not any(vars(args).values()):
        check_source()
        for stage in ["language", "visual", "visual_sft"]:
            n = end_step(stage)
            assert n > 0
            print(stage, "updates", n)
        assert reference_rate("visual", 4) == 1e-5 and reference_rate("sft", 640) == 7e-6
        print("Configuration only. Pass --inputs to verify prepared data.")
    lang = (LANG / "language.json").is_file()
    multimodal = bool(available_plans())
    if args.inputs and not (lang or multimodal):
        parser.error("No prepared inputs. Run python3 -m data_process.prepare first.")
    if args.language or args.inputs and lang:
        print("Language conversations", len(language.course()[0]))
    if args.plans or args.inputs and multimodal:
        print("Loss audit", loss_audit())
    if args.inputs and multimodal:
        print("Inputs", check_inputs())


if __name__ == "__main__":
    main()
