"""Validate the frozen release manifest and stream hash-named PNGs from local shards."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import multiprocessing
import re
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import BytesIO
from pathlib import PurePosixPath

from data_process.prepare import digest

from .verify import check_digest

SHARDS = tuple(f"images/images-{i:03d}.tar" for i in range(27))
RGB = re.compile(r"[0-9a-f]{64}")
N_IMAGES = 110514


def verify_files(root, required, metadata_only):
    """Require standard SHA-256 records for each file consumed by this mode."""
    checksums = {}
    for n, line in enumerate((root / "SHA256SUMS").read_text(encoding="utf-8").splitlines(), 1):
        sha, sep, name = line.partition("  ")
        if name.startswith("./"):
            name = name[2:]
        p = PurePosixPath(name)
        if (
            not sep
            or not RGB.fullmatch(sha)
            or not name
            or p.is_absolute()
            or ".." in p.parts
            or str(p) != name
            or name in checksums
            or "\\" in name
        ):
            raise ValueError(f"Invalid or repeated SHA256SUMS record at line {n}")
        checksums[name] = sha
    for name in required:
        if name not in checksums:
            raise ValueError(f"Checksum missing for {name}")
        if digest(root / name) != checksums[name]:
            raise ValueError(f"Checksum mismatch for {name}")
        check_digest(name, checksums[name])
    for name in SHARDS:
        if name not in checksums or (not metadata_only and not (root / name).is_file()):
            raise ValueError(f"Missing shard checksum or archive for {name}")
        check_digest(name, checksums[name])
    return checksums


def image_catalog(root):
    """CSV rows follow tar order. Image-token indices use the independent JSON order."""
    images = json.loads((root / "images/images.json").read_bytes())
    if not isinstance(images, list) or len(images) != N_IMAGES or len(set(images)) != len(images):
        raise ValueError("Invalid image order or duplicate RGB names")
    names = set(images)
    catalog = defaultdict(dict)
    stages = {"visual": set(), "sft": set()}
    with gzip.open(root / "images/image-index.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        for n, r in enumerate(csv.DictReader(stream), 2):
            rgb = r["rgb_sha256"]
            name = f"images/{rgb}.png"
            if not RGB.fullmatch(rgb) or name not in names:
                raise ValueError(f"Unexpected or duplicate image digest at CSV line {n}")
            names.remove(name)
            shard = "images/" + r["shard"]
            if shard not in SHARDS or int(r["index_in_shard"]) != len(catalog[shard]):
                raise ValueError(f"Image shard or ordinal differs at CSV line {n}")
            stage = r["stage"]
            if stage not in stages:
                raise ValueError(f"Invalid image stage at CSV line {n}")
            stages[stage].add(name)
            catalog[shard][name] = len(catalog[shard])
    if names or set(catalog) != set(SHARDS):
        raise ValueError("Incomplete image or shard catalog")
    return images, catalog, stages


def unpack_shard(root, destination, shard, expected, checksum):
    """Validate one independent shard without accepting archive paths or links."""
    from PIL import Image

    path = root / shard
    if digest(path) != checksum:
        raise ValueError(f"Image archive checksum mismatch: {shard}")
    seen = set()
    try:
        with tarfile.open(path, mode="r|", bufsize=1024 * 1024) as archive:
            for entry in archive:
                if not entry.isfile() or entry.issparse() or not 0 < entry.size <= 4 * 1024**2:
                    raise ValueError(f"Invalid PNG member in {shard}")
                name = entry.name if "/" in entry.name else "images/" + entry.name
                if name not in expected or name in seen:
                    raise ValueError(f"Unexpected or duplicate archive member in {shard}")
                if expected[name] != len(seen):
                    raise ValueError(f"Unexpected member order in {shard}")
                data = archive.extractfile(entry).read()
                with Image.open(BytesIO(data)) as image:
                    if image.format != "PNG" or image.size != (512, 512):
                        raise ValueError(f"Expected a 512 by 512 PNG in {shard}")
                    rgb = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
                if name != f"images/{rgb}.png":
                    raise ValueError(f"Decoded RGB digest mismatch in {shard}")
                with (destination / (rgb + ".png")).open("xb") as out:
                    out.write(data)
                seen.add(name)
    except tarfile.TarError as error:
        raise ValueError(f"Invalid archive {shard}") from error
    if seen != expected.keys():
        raise ValueError(f"Incomplete archive {shard}")
    return len(seen)


def install_images(root, destination, catalog, checksums, workers=6):
    """Workers own disjoint shards and write directly to unique names in staging."""
    if workers < 1:
        raise ValueError("Image workers must be positive")
    destination.mkdir(parents=True, exist_ok=False)
    jobs = [
        (root, destination, shard, table, checksums[shard]) for shard, table in sorted(catalog.items())
    ]
    if workers == 1 or len(jobs) < 2:
        return sum(unpack_shard(*job) for job in jobs)
    count = 0
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pending = {pool.submit(unpack_shard, *job): job[2] for job in jobs}
        try:
            for i, future in enumerate(as_completed(pending), 1):
                count += future.result()
                print(
                    f"Verified shard {i}/{len(jobs)} ({pending[future]}), {count:,} images",
                    file=sys.stderr,
                    flush=True,
                )
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return count
