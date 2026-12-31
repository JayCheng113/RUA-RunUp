"""Optional CPU tensor check against prepared episodes, with a small deterministic logit probe."""

import gzip
import json
import sys

from .audit import check_inputs
from .recipe import BASE, PLANS, SRC, available_plans, load, plan


def main():
    import torch

    check_inputs()
    sys.path.insert(0, str(SRC))
    from . import packed

    torch.set_num_threads(1)
    with gzip.open(PLANS / "positions.json.gz", "rt") as f:
        spans = json.load(f)

    # The source tokenizer maps the image pad token to 248056.
    # Training itself takes this value from the local base model configuration.
    image_id = load(BASE / "config.json")["image_token_id"] if (BASE / "config.json").is_file() else 248056

    def read(doc):
        return packed.data(doc, image_id)

    for key, meta in packed.spec.items():
        ids, labels, lengths, kinds, images = read(key)
        assert len(ids) == meta["tokens"] and len(images) == meta["images"]
        mask = labels.ne(-100)
        assert int(mask.sum()) == meta["labels"] and torch.equal(ids[mask], labels[mask])
        assert torch.equal(kinds.ne(0), mask)
        for a, b in spans[key]:
            assert (lengths[a:b] == b - a).all()
    print("Verified tensor rows", len(packed.spec))

    # The probe uses the prepared shift, masks and answer boundaries. A small
    # vocabulary keeps the gradient check independent of any model weights.
    def compare(stage, step):
        answers = step["answers"]
        parameter = torch.tensor(0.07, requires_grad=True)
        local = reference = 0.0
        n = 0
        for group in step["microbatches"]:
            rows = [read(doc) for doc in group]
            labels = packed.pad([r[1] for r in rows], -100)
            mask = packed.pad([torch.ones_like(r[0]) for r in rows], 0)
            target = packed.sp.shift_targets(labels, mask).flatten()
            target = torch.where(target == -100, target, target % 3)
            lengths = packed.pad([r[2] for r in rows], 0)
            weights = torch.nn.functional.pad(lengths[:, 1:], (0, 1))[mask.bool()]
            coeff = weights.gt(0).float() / weights.clamp_min(1)
            features = torch.arange(len(target) * 3).reshape(-1, 3).float().sin()
            logits = parameter * features
            token_loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
            offset = 0
            for key in group:
                for a, b in spans[key]:
                    reference = reference + token_loss[offset + a - 1 : offset + b - 1].mean() / answers
                    n += 1
                offset += packed.spec[key]["tokens"]
            for x, y, w in zip(logits.chunk(8), target.chunk(8), coeff.chunk(8)):
                local = local + packed.ce(x, y, w, answers)[0] / 8
        assert n == answers
        gradient = torch.autograd.grad(local, parameter, retain_graph=True)[0]
        expected = torch.autograd.grad(reference, parameter)[0]
        torch.testing.assert_close(local, reference, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(gradient, expected, atol=2e-6, rtol=1e-6)
        print(
            stage,
            "step",
            step["step"],
            "answers",
            answers,
            "loss difference",
            float((local - reference).detach().abs()),
            "gradient difference",
            float((gradient - expected).abs()),
        )

    for stage in available_plans():
        rows = plan(stage)["steps"]
        compare(stage, rows[0])
        smallest = min(rows, key=lambda r: r["answers"])
        if smallest is not rows[0]:
            compare(stage, smallest)


if __name__ == "__main__":
    main()
