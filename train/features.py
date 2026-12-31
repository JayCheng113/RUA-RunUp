"""Build the read-only BF16 image cache immediately before the trainable merger."""

import hashlib
import os
import time
from functools import partial

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from .recipe import (
    BASE,
    EX,
    FEATURE_BYTES,
    RANKS,
    check_feature_shard,
    encoder_digest,
    feature_parts,
    load,
    save,
    sha,
)


class Frames(torch.utils.data.Dataset):
    def __init__(self, keys):
        self.keys = keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, j):
        key = self.keys[j]
        with Image.open(EX / "images" / (key + ".png")) as image:
            rgb = image.convert("RGB")
            assert rgb.size == (512, 512) and hashlib.sha256(rgb.tobytes()).hexdigest() == key, key
            return np.array(rgb)


def prepare(batch, processor):
    v = processor.image_processor(images=[Image.fromarray(a) for a in batch], return_tensors="pt")
    assert (v.image_grid_thw == torch.tensor([[1, 32, 32]])).all()
    return v.pixel_values.bfloat16(), v.image_grid_thw


def extract(index_path, dst, vis, processor, rank):
    dst.mkdir(parents=True, exist_ok=True)
    frames = Frames(load(index_path)[rank::RANKS])
    receipt = dst / f"checked{rank}.json"
    signature = sha(index_path)
    fingerprint = encoder_digest(vis)
    fn = dst / f"v{rank}.bin"
    if receipt.exists():
        check_feature_shard(dst, rank, fingerprint, signature, len(frames))
        return
    loader = torch.utils.data.DataLoader(
        frames,
        batch_size=24,
        num_workers=3,
        pin_memory=True,
        collate_fn=partial(prepare, processor=processor),
        prefetch_factor=2,
    )
    part = fn.with_suffix(".tmp")
    start = time.monotonic()
    done = 0
    digest = hashlib.sha256()
    with torch.inference_mode(), part.open("wb") as output:
        for j, (pix, grid) in enumerate(loader):
            h = vis(pix.cuda(non_blocking=True), grid_thw=grid.cuda(non_blocking=True), return_dict=True)
            a = h.last_hidden_state
            assert a.shape == (len(grid) * 1024, 1024)
            assert a.dtype == torch.bfloat16 and torch.isfinite(a).all()
            if j < 2:
                assert torch.equal(vis.merger(a), h.pooler_output)
            data = memoryview(a.contiguous().view(torch.int16).cpu().numpy()).cast("B")
            digest.update(data)
            if output.write(data) != len(data):
                raise OSError(f"Short write for {part}")
            done += len(grid)
            if not rank and j % 15 == 0:
                print("CACHE", dst, done, len(frames), time.monotonic() - start, flush=True)
    assert done == len(frames) and part.stat().st_size == FEATURE_BYTES * len(frames)
    part.replace(fn)
    save(
        receipt,
        dict(
            rank=rank,
            num=done,
            sha=signature,
            encoder=fingerprint,
            shard_sha256=digest.hexdigest(),
            wall=time.monotonic() - start,
        ),
    )
    print("FEATURES_OK", dst, rank, done, flush=True)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == RANKS
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    processor = AutoProcessor.from_pretrained(BASE, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    vis = model.model.visual.eval().requires_grad_(False).to("cuda")
    del model
    for index_path, dst in feature_parts():
        extract(index_path, dst, vis, processor, rank)


if __name__ == "__main__":
    main()
