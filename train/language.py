"""Replay the joint language curriculum in order using its original 64-step schedule."""

import gzip
import json
import math
import sys
import time
from pathlib import Path

from .checkpoints import commit_checkpoint, install_plan_callback
from .recipe import BASE, cfg, check_source, end_step, load, match, run_path
from .recipe import LANG as ROOT

RUN = run_path("language")
FINAL = end_step("language")
HORIZON = max(cfg["language_horizon"], FINAL)
WARMUP = math.ceil(0.05 * HORIZON)


def lr(n):
    return 1e-5 * (
        n / WARMUP if n < WARMUP else 0.5 * (1 + math.cos(math.pi * (n - WARMUP) / (HORIZON - WARMUP)))
    )


def check_lr(values, n):
    values = list(values)
    assert values and all(abs(float(v) - lr(n)) < 1e-12 for v in values), (n, values)


def course():
    """Read the ordered language curriculum and validate every supervised turn."""
    manifest = load(ROOT / "language.json")
    for name in ("language.jsonl", "language.masked.jsonl.gz"):
        if name in manifest.get("files", {}):
            match(ROOT / name, manifest["files"][name])
    examples = list(map(json.loads, (ROOT / "language.jsonl").read_bytes().splitlines()))
    with gzip.open(ROOT / "language.masked.jsonl.gz", "rt") as stream:
        rows = list(map(json.loads, stream))
    assert rows and len(examples) == len(rows) == len({r["sample_id"] for r in rows})
    batches = []
    for j, (x, r) in enumerate(zip(examples, rows)):
        assert all(x[k] == r[k] for k in ("sample_id", "types", "step"))
        if r["step"] == len(batches) + 1:
            batches.append([])
        assert batches and r["step"] == len(batches)
        batches[-1].append(j)
        ids, labels = r["input_ids"], r["labels"]
        assert len(ids) == len(labels) and labels[0] == -100
        assert all(y == -100 or y == t for t, y in zip(ids, labels))
        turns = sum(a == -100 and b != -100 for a, b in zip(labels, labels[1:]))
        assert turns == len(r["types"]) == len(x["loss_message_indices"]) > 0
        assert all(x["messages"][i]["role"] == "assistant" for i in x["loss_message_indices"])
    expected = manifest["batches"]
    assert len(expected) == len(batches) == FINAL
    for step, (batch, stats) in enumerate(zip(batches, expected), 1):
        assert stats["step"] == step
        assert sum(len(rows[j]["input_ids"]) for j in batch) == stats["input_tokens"]
        assert (
            sum(len(rows[j]["labels"]) - rows[j]["labels"].count(-100) for j in batch)
            == stats["supervised_tokens"]
        )
        assert sum(len(rows[j]["types"]) for j in batch) == stats["actions"]
    return rows, batches, expected


def verify(records, expected):
    assert len(records) == len(expected) == FINAL
    for i, (row, batch) in enumerate(zip(records, expected), 1):
        assert row["step"] == i and row["actions"] == sum(x["actions"] for x in expected[:i])
        assert row["tokens"] == batch["input_tokens"] and row["supervised"] == batch["supervised_tokens"]
        check_lr([row["actual_lr"], row["lr"]], i - 1)
        check_lr([row["next_lr"]], i)
        assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("loss", "grad"))


def verify_checkpoint(expected):
    import torch
    from safetensors import safe_open

    verify(list(map(json.loads, (RUN / "steps.jsonl").read_bytes().splitlines())), expected)
    ckpt = RUN / "ckpt" / f"checkpoint-{FINAL}"
    state = json.loads((ckpt / "trainer_state.json").read_bytes())
    assert state["global_step"] == FINAL and state["max_steps"] == HORIZON
    sched = torch.load(ckpt / "scheduler.pt", map_location="cpu", weights_only=True)
    assert sched["last_epoch"] == FINAL and sched["_step_count"] == FINAL + 1
    check_lr(sched["_last_lr"], FINAL)
    assert (ckpt / "latest").read_text().strip() == f"global_step{FINAL}"
    ds = ckpt / f"global_step{FINAL}"
    assert (ds / "mp_rank_00_model_states.pt").stat().st_size > 0
    for rank in range(8):
        assert (ckpt / f"rng_state_{rank}.pth").stat().st_size > 0
        assert (ds / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").stat().st_size > 0
    for filename in ("config.json", "tokenizer.json"):
        assert json.loads((ckpt / filename).read_bytes())
    weights = sorted(ckpt.glob("*.safetensors"))
    size = sum(p.stat().st_size for p in weights)
    assert size > 8_000_000_000
    index = ckpt / "model.safetensors.index.json"
    mapping = json.loads(index.read_bytes())["weight_map"] if index.exists() else {}
    if not mapping:
        assert weights == [ckpt / "model.safetensors"]
    keys = {}
    for path in weights:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            assert not keys.keys() & set(f.keys())
            keys.update(dict.fromkeys(f.keys(), path.name))
    assert not mapping or mapping == keys
    assert any(".visual." in "." + k for k in keys)
    assert any(k.endswith("embed_tokens.weight") for k in keys)
    ready = commit_checkpoint(
        ckpt,
        "language",
        FINAL,
        actions=sum(x["actions"] for x in expected),
        at=time.time(),
        weight_bytes=size,
        tensors=len(keys),
    )
    print("LANG_READY", ckpt, ready["step"], ready["tensors"])


def install_course(z, torch, rows, batches, expected):
    dist = torch.distributed
    original_install = z.sequence_parallel.install
    original_args = z.TrainingArguments

    def sources(folder, names):
        assert folder == ROOT and names == ["synthetic"]
        return ["course"], ROOT

    class Conversations(torch.utils.data.Dataset):
        def __init__(self, files, processor, root):
            assert files == ["course"] and processor.tokenizer.pad_token_id is not None

        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            ids = torch.tensor([row["input_ids"]], dtype=torch.long)
            return dict(
                input_ids=ids,
                labels=torch.tensor([row["labels"]], dtype=torch.long),
                attention_mask=torch.ones_like(ids),
                mm_token_type_ids=torch.zeros_like(ids),
            )

    def training_layers(model, size, **kw):
        assert size == 8 and kw["pack_episodes"]
        original_install(model, size, **kw)
        model.model.visual.requires_grad_(False)
        assert all(
            p.requires_grad != name.startswith("model.visual.") for name, p in model.named_parameters()
        )
        if dist.get_rank() == 0:
            print("TRAINABLE", sum(p.numel() for p in model.parameters() if p.requires_grad))

    def arguments(**kw):
        assert kw["learning_rate"] == 1e-5
        kw["seed"] = kw["data_seed"] = cfg["training_seed"]
        assert kw["warmup_steps"] == 0.05 and kw["lr_scheduler_type"] == "cosine"
        assert kw["gradient_accumulation_steps"] == kw["logging_steps"] == 1
        assert Path(kw["output_dir"]) == RUN / "ckpt"
        kw.update(
            max_steps=HORIZON,
            num_train_epochs=1,
            per_device_train_batch_size=max(map(len, batches)),
            dataloader_num_workers=0,
            logging_nan_inf_filter=False,
            save_strategy="no",
            save_total_limit=None,
            save_only_model=False,
        )
        return original_args(**kw)

    class Audit(z.TrainerCallback):
        def __init__(self, trainer):
            self.tr = trainer

        def on_train_begin(self, args, state, control, **kw):
            assert state.global_step == 0 and state.max_steps == HORIZON
            assert args.get_warmup_steps(HORIZON) == WARMUP and dist.get_world_size() == 8
            self.start = self.last = time.monotonic()

        def on_step_begin(self, args, state, control, **kw):
            n = state.global_step
            assert 0 <= n < FINAL
            check_lr(self.tr.lr_scheduler.get_last_lr(), n)
            groups = self.tr.model_wrapped.optimizer.optimizer.param_groups
            check_lr((group["lr"] for group in groups), n)
            self.used_lr = float(groups[0]["lr"])

        def on_step_end(self, args, state, control, **kw):
            i = state.global_step
            assert 1 <= i <= FINAL
            engine = self.tr.model_wrapped
            assert engine.skipped_steps == 0 and int(engine.global_steps) == i
            check_lr(self.tr.lr_scheduler.get_last_lr(), i)
            batch = expected[i - 1]
            assert self.tr.packed_tokens == batch["input_tokens"], i
            assert self.tr.supervised_tokens == batch["supervised_tokens"], i
            usage = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(),
                    torch.cuda.max_memory_reserved(),
                    -torch.cuda.mem_get_info()[0],
                ],
                device="cuda",
                dtype=torch.long,
            )
            dist.all_reduce(usage, op=dist.ReduceOp.MAX)
            memory = [round(abs(v) / 2**30, 3) for v in usage.tolist()]
            now = time.monotonic()
            self.tr.snap = dict(
                step=i,
                t=time.time(),
                seconds=now - self.last,
                elapsed=now - self.start,
                mem=memory,
                tokens=batch["input_tokens"],
                supervised=batch["supervised_tokens"],
                actions=sum(x["actions"] for x in expected[:i]),
                actual_lr=self.used_lr,
                next_lr=lr(i),
            )
            self.last = now
            control.should_save = i in cfg["save_steps"]["language"] or i == FINAL
            control.should_training_stop = i == FINAL

    class Trainer(z.EpisodeTrainer):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            install_plan_callback(self, z, Audit(self))

        def train(self, *args, **kw):
            assert kw["resume_from_checkpoint"] is None
            return super().train(*args, **kw)

        def get_train_dataloader(self):
            # One sequence-parallel group. All ranks consume the same ordered conversations.
            return z.EpisodeLoader(
                self.train_dataset,
                batch_sampler=batches,
                collate_fn=self.data_collator,
                num_workers=0,
                pin_memory=True,
            )

        def log(self, logs, start_time=None):
            if "loss" in logs and self.state.is_world_process_zero:
                row = dict(
                    self.snap,
                    loss=float(logs["loss"]),
                    grad=float(logs["grad_norm"]),
                    lr=float(logs["learning_rate"]),
                )
                assert row["step"] == self.state.global_step
                check_lr([row["lr"]], row["step"] - 1)
                assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("loss", "grad"))
                with (RUN / "steps.jsonl").open("a") as f:
                    print(json.dumps(row, allow_nan=False), file=f)
                print("LANG_STEP", row)
            return super().log(logs, start_time)

    seed = z.set_seed
    z.set_seed = lambda _: seed(cfg["training_seed"])
    z.resolve_sources = sources
    z.PaddedEpisodes = Conversations
    z.sequence_parallel.install = training_layers
    z.TrainingArguments = arguments
    z.EpisodeTrainer = Trainer


def main():
    if not __debug__:
        raise RuntimeError("Language checks require Python assertions")
    rows, batches, expected = course()
    if sys.argv[1:] == ["--check"]:
        print("LANG_DATA_OK", len(rows), len(batches))
        return
    if sys.argv[1:] == ["--verify"]:
        verify_checkpoint(expected)
        return
    assert ROOT.is_dir()
    assert sys.argv[1:3] == ["--model", str(BASE)] and "--preflight" not in sys.argv
    import torch
    import turborua.sft.zero2 as z

    check_source()
    assert z.modeling_qwen3_5.is_fast_path_available
    install_course(z, torch, rows, batches, expected)
    z.main()


if __name__ == "__main__":
    main()
