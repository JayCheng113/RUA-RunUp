"""Per-rank image reads, ordered ragged episodes and per-answer cross entropy."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling
from turborua.sft import sequence_parallel as sp

from .recipe import BASE, CACHE, PLANS, RANKS, feature_parts, load, select

Rank = int(os.getenv("RANK", "0"))
spec = {q["id"]: q for q in map(json.loads, (PLANS / "lengths.jsonl").read_bytes().splitlines())}


def source(meta):
    return meta.get("src") or meta.get("kind") or meta["part"]


parts = sorted({source(m) for m in spec.values()})


feature_lists = [load(path) for path, _ in feature_parts()]
roots = [dst for _, dst in feature_parts()]
index = {h: (j * 8 + k % 8, k // 8) for j, img in enumerate(feature_lists) for k, h in enumerate(img)}
files = [index[Path(s).stem] for s in load(CACHE / "images.json")]


def data(x, image_token_id):
    """Each labeled token carries its full answer length, even across rank boundaries."""
    with np.load((CACHE / "rows") / (x + ".npz"), allow_pickle=False) as f:
        tok = torch.from_numpy(f["input_ids"]).long()
        lab = torch.from_numpy(f["labels"]).long()
        spans = f["spans"]
        ix = [files[n] for n in f["images"]]
    assert min(ix)[0] >= 0 and (tok == image_token_id).sum().item() == len(ix) * 256
    w = torch.zeros_like(tok, dtype=torch.int32)
    ty = torch.zeros_like(tok, dtype=torch.long)
    meta = spec[x]
    pn = 1 + parts.index(source(meta))
    for *_, a, b in spans:
        w[a:b] = b - a
        ty[a:b] = pn
    assert (w.gt(0) == lab.ne(-100)).all() and len(spans) == meta["n"]
    assert abs(float((w.gt(0).float() / w.clamp_min(1)).sum()) - len(spans)) < 1e-4
    return tok, lab, w, ty, ix


def pad(xs, val):
    return torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=val)


class Batch(torch.utils.data.Dataset):
    def __init__(self, stage, lo, hi):
        self.image_token_id = load(BASE / "config.json")["image_token_id"]
        self.pad_id = load(BASE / "tokenizer_config.json").get("pad_token_id") or 248044
        self.stage = stage
        self.lo = lo
        self.hi = hi
        self.features = None

    def __len__(self):
        return self.hi - self.lo

    def micro(self, g):
        if self.features is None:
            self.features = [
                (
                    torch.from_file(
                        str(path / f"v{r}.bin"),
                        shared=False,
                        size=len(img[r::8]) * 1024 * 1024,
                        dtype=torch.bfloat16,
                    ).view(-1, 1024, 1024)
                    if img[r::8]
                    else None
                )
                for path, img in zip(roots, feature_lists)
                for r in range(8)
            ]
        ex = [data(x, self.image_token_id) for x in g]
        ids, labels, weights, types, images = zip(*ex)
        tokens = pad(ids, self.pad_id)
        mask = pad([torch.ones_like(u) for u in ids], 0)
        pics = sum(images, [])
        n = (len(pics) + 7) // 8
        idx = pics[Rank * n : (Rank + 1) * n] + [pics[0]] * n
        part = torch.stack([self.features[r][offset] for r, offset in idx[:n]])
        assert tokens.numel() <= 131072
        return dict(
            input_ids=tokens,
            attention_mask=mask,
            mm_token_type_ids=(tokens == self.image_token_id).long(),
            image_grid_thw=torch.tensor([[1, 32, 32]] * len(pics), dtype=torch.long),
            pixels=part,
            labels=pad(labels, -100),
            weights=pad(weights, 0),
            kinds=pad(types, 0),
        )

    def __getitem__(self, j):
        i = self.lo + j + 1
        s = select(self.stage, i)
        return {"step_id": i, "blocks": [self.micro(g) for g in s["microbatches"]]}


def vpass(self, hidden_states, grid_thw, **kw):
    assert hidden_states.shape[1] == 1024
    return BaseModelOutputWithPooling(
        last_hidden_state=hidden_states, pooler_output=self.merger(hidden_states)
    )


def localize(block):
    """Gather frozen patches. Shift all three supervision fields before sharding."""
    d = block.copy()
    mask = d["attention_mask"]
    pix = d.pop("pixels")
    buf = pix.new_empty((pix.size(0) * 8, *pix.shape[1:]))
    dist.all_gather_into_tensor(buf, pix.contiguous())
    d["pixel_values"] = buf[: len(d["image_grid_thw"])].flatten(0, 1)
    y = sp.shift_targets(d.pop("labels"), mask)

    def shift(k):
        w = d.pop(k)
        return F.pad(w[:, 1:], (0, 1), value=0)[mask.bool()].unsqueeze(0)

    wl = shift("weights")
    assert wl.dtype == torch.int32
    w = wl.gt(0).float() / wl.clamp_min(1)
    t = shift("kinds")
    return (
        d,
        sp.local_tokens(y, -1, -100).flatten(),
        sp.local_tokens(w, -1).flatten(),
        sp.local_tokens(t, -1).flatten(),
    )


def ce(logits, tgt, coef, answers):
    """ZeRO averages gradients across eight ranks sharing one update."""
    tok = F.cross_entropy(logits.float(), tgt, ignore_index=-100, reduction="none")
    return (tok * coef).sum() * (RANKS / answers), tok.detach()


def fwd(self, blocks, answers, **kwargs):
    if dist.get_world_size() != RANKS:
        raise RuntimeError("Per-answer ZeRO reduction requires eight ranks")
    total = None
    stats = torch.zeros((4, len(parts) + 1), dtype=torch.float32, device="cuda")
    for b in blocks:
        d, y, w, k = localize(b)
        keep = torch.where(y != -100)[0]
        # Empty shards participate in collectives using one ignored target.
        if not keep.numel():
            keep = torch.zeros(1, device="cuda", dtype=torch.long)
        h = self.model(**d, use_cache=False, return_dict=True).last_hidden_state
        assert h.shape[0] == 1 and h.size(1) == y.numel()
        logits = self.lm_head(h[0].index_select(0, keep))
        v = y[keep]
        coef = w[keep]
        loss, raw = ce(logits, v, coef, answers)
        total = loss if total is None else total + loss
        ks = k[keep]
        with torch.no_grad():
            vals = torch.stack((raw * coef, coef, raw, (v != -100).float()))
            stats.scatter_add_(1, ks.expand_as(vals), vals)
    dist.all_reduce(stats)
    return {"loss": total, "stats": stats.detach()}
