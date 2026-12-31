"""The 64-step visual course and the 2.5-epoch robot SFT stage."""

import json
import math
import os
import shutil
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
from turborua.sft import zero2 as z

from .checkpoints import commit_checkpoint, install_plan_callback
from .packed import Batch, Rank, fwd, parts, vpass
from .recipe import (
    BASE,
    EX,
    RANKS,
    cfg,
    check_model,
    check_vis,
    checkpoints,
    end_step,
    keep_layers,
    load,
    model_path,
    run_path,
    save,
    select,
    sha,
    signature,
)

if int(os.environ["WORLD_SIZE"]) != RANKS or int(os.environ["LOCAL_WORLD_SIZE"]) != RANKS:
    raise RuntimeError("Packed training requires one node with eight ranks")

stage = os.environ["TRAIN_STAGE"]
start = int(os.environ["FROM_STEP"])
stop = int(os.environ["UNTIL"])
assert stage in ("visual", "visual_sft")
end = end_step(stage)
assert 0 <= start < stop <= end
saves = checkpoints(stage, start, stop)
run = run_path(stage)
src = run / "ckpt" / f"checkpoint-{start}" if start else model_path(stage)
assert src == Path(sys.argv[sys.argv.index("--model") + 1])
assert run == Path(sys.argv[sys.argv.index("--run") + 1])
fingerprint = signature()


def lr(i):
    return select(stage, min(i, end))["lr"]


def rates(vals, n):
    assert abs(max(vals) - lr(n)) < 1e-12 and abs(min(vals) - lr(n) / 2) < 1e-12, (n, vals, lr(n))


def validate(ck, i):
    assert load(ck / "trainer_state.json")["global_step"] == i
    assert (ck / "latest").read_text().strip() == f"global_step{i}"
    assert len(list(ck.rglob("*optim_states.pt"))) == 8
    assert all((ck / f"rng_state_{n}.pth").is_file() for n in range(8))
    scheduler = torch.load(ck / "scheduler.pt", map_location="cpu", weights_only=True)
    assert scheduler["last_epoch"] == i
    rates(scheduler["_last_lr"], i + 1)
    assert sum(f.stat().st_size for f in ck.glob("model*.safetensors")) > 8e9
    check_model(ck)


def state_for(i):
    return dict(stage=stage, step=i, signature=fingerprint, next=select(stage, i + 1) if i < end else None)


def finish(ck, i):
    """Publish the ready marker after checking all ZeRO shards and the scheduler."""
    for filename in ("preprocessor_config.json", "video_preprocessor_config.json"):
        dest = ck / filename
        if not dest.exists() and (BASE / filename).is_file():
            tmp = ck / (filename + ".new-" + str(os.getpid()))
            shutil.copyfile(BASE / filename, tmp)
            assert sha(tmp) == sha(BASE / filename)
            tmp.replace(dest)
    validate(ck, i)
    save(ck / "course_state.json", state_for(i))
    commit_checkpoint(ck, stage, i, ts=time.time(), next_lr=lr(i + 1))
    print("SAVE_OK", stage, i, flush=True)


if start:
    assert load(src / "course_state.json") == state_for(start)
    assert load(src / "ready.json")["next_lr"] == lr(start + 1)
    validate(src, start)
seed = z.set_seed
z.set_seed = lambda _: seed(cfg["training_seed"])
z.get_last_checkpoint = lambda path: str(src) if start else None
assert z.modeling_qwen3_5.is_fast_path_available
z.apply_liger_kernel_to_qwen3_5 = lambda *args, **kw: None
z.resolve_sources = lambda folder, names: (["combined"], EX)
z.PaddedEpisodes = lambda files, processor, root: Batch(stage, 0, end)
old = z.TrainingArguments


def args(**kw):
    kw["seed"] = kw["data_seed"] = cfg["training_seed"]
    kw.update(
        max_steps=end,
        num_train_epochs=1,
        save_strategy="no",
        save_total_limit=None,
        learning_rate=1e-5,
        warmup_steps=0,
        ignore_data_skip=True,
        per_device_train_batch_size=1,
        dataloader_num_workers=0,
        logging_nan_inf_filter=False,
    )
    return old(**kw)


z.TrainingArguments = args
install = z.sequence_parallel.install


def prep(model, size, **kw):
    assert (
        size == 8
        and kw["pack_episodes"]
        and all(
            q.requires_grad == (not k.startswith("model.visual.") or k.startswith("model.visual.merger."))
            for k, q in model.named_parameters()
        )
    )
    install(model, size, **kw)
    v = model.model.visual
    check_vis(v)
    v.forward = types.MethodType(vpass, v)
    model.forward = types.MethodType(fwd, model)
    assert len(model.model.language_model.layers) == 32
    dist.barrier()


z.sequence_parallel.install = prep


def verify(t, i):
    eng = t.model_wrapped
    assert eng.skipped_steps == 0 and eng.global_steps == i, (i, eng.skipped_steps, eng.global_steps)
    rates(t.lr_scheduler.get_last_lr(), i + 1)
    opt = eng.optimizer.optimizer
    assert len(opt.param_groups) == len(opt.state)
    for q in opt.state.values():
        assert int(q["step"]) == i
    rates([g["lr"] for g in opt.param_groups], i + 1)


class Callback(z.TrainerCallback):
    def __init__(self, t):
        self.t = t

    def on_train_begin(self, args, state, control, **kw):
        assert state.global_step == start and state.max_steps == end and args.gradient_accumulation_steps == 1
        rates(self.t.lr_scheduler.get_last_lr(), start + 1)
        if start:
            verify(self.t, start)
        self.layers = list(self.t.model.model.language_model.layers)
        assert all(layer.gradient_checkpointing for layer in self.layers)
        if start and not Rank:
            print(
                "RESUME_OK",
                stage,
                start,
                "Adam/scheduler/ZeRO restored",
                self.t.lr_scheduler.get_last_lr(),
                flush=True,
            )
        if not Rank:
            print("BEGIN", stage, start, stop, lr(start + 1), flush=True)
        self.last = time.monotonic()

    def on_step_begin(self, args, state, control, **kw):
        i = state.global_step + 1
        torch.cuda.reset_peak_memory_stats()
        rates(self.t.lr_scheduler.get_last_lr(), i)
        # Keep gradients exact. Checkpoint more layers on the few extra-long or multi-micro steps.
        self.keep = keep_layers(stage, i)
        for j, layer in enumerate(self.layers):
            layer.gradient_checkpointing = j >= self.keep

    def on_step_end(self, args, state, control, **kw):
        t = self.t
        i = state.global_step
        verify(t, i)
        q = select(stage, i)
        mx = torch.tensor(
            [
                torch.cuda.max_memory_allocated(),
                torch.cuda.max_memory_reserved(),
                -torch.cuda.mem_get_info()[0],
            ],
            device="cuda",
            dtype=torch.long,
        )
        dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        mem = [round(abs(x) / 2**30, 3) for x in mx.tolist()]
        elapsed = time.monotonic() - self.last
        self.last = time.monotonic()
        tps = q["tokens"] / elapsed
        t.snap = dict(
            step=i,
            t=time.time(),
            saved_layers=self.keep,
            lr=lr(i),
            merger_lr=lr(i) / 2,
            seconds=elapsed,
            mem=mem,
            peak_gb=mem[0],
            tokens=q["tokens"],
            supervised=q["labels"],
            tps=tps,
            mfu=100 * 6 * 4e9 * tps / (8 * 312e12),
            actions=q["answers"],
            stage=stage,
            source_step=q["plan"],
            part=q["train_stage"],
            micro=len(q["microbatches"]),
            **t.metrics,
        )
        control.should_save = i in saves
        if i >= stop:
            control.should_training_stop = True

    def on_save(self, args, state, control, **kw):
        i = state.global_step
        dist.barrier()
        if Rank == 0:
            ck = run / "ckpt" / f"checkpoint-{i}"
            finish(ck, i)
        dist.barrier()


class Trainer(z.EpisodeTrainer):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        install_plan_callback(self, z, Callback(self))

    def get_train_dataloader(self):
        return z.EpisodeLoader(
            Batch(stage, start, end),
            batch_size=None,
            num_workers=1,
            pin_memory=True,
            prefetch_factor=3,
            persistent_workers=True,
        )

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer or self.optimizer, lambda n: lr(n + 1) / 1e-5
            )
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        i = self.state.global_step + 1
        assert inputs["step_id"] == i, (inputs["step_id"], i)
        answers = select(stage, i)["answers"]
        outputs = model(blocks=inputs["blocks"], answers=answers)
        data, wt, tok, n = outputs["stats"].tolist()
        q = select(stage, i)
        assert abs(sum(wt) - answers) < 0.015 and sum(n) == q["labels"], (wt, n, q["labels"])
        self.metrics = dict(answer_ce=sum(data) / answers, token_ce=sum(tok) / sum(n))
        for k, name in enumerate(parts, 1):
            if wt[k] > 0.1:
                self.metrics[name + "_loss"] = data[k] / wt[k]
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    def log(self, logs, start_time=None):
        if "loss" in logs and self.is_world_process_zero():
            v = dict(self.snap, loss=float(logs["loss"]), grad=float(logs["grad_norm"]))
            print("STEP", json.dumps(v), flush=True)
            assert 0 < v["grad"] < float("inf") and abs(v["loss"] - v["answer_ce"]) < 0.004, v
            dest = run / "steps.jsonl"

            with dest.open("a") as fp:
                print(json.dumps(v, allow_nan=False), file=fp, flush=True)
        return z.Trainer.log(self, logs, start_time)


if __name__ == "__main__":
    z.EpisodeTrainer = Trainer
    z.main()
    if not Rank:
        rows = list(map(json.loads, (run / "steps.jsonl").read_text().splitlines()))
        assert [r["step"] for r in rows] == list(range(1, stop + 1))
        assert all(
            r["lr"] == lr(r["step"])
            and r["merger_lr"] == lr(r["step"]) / 2
            and r["tokens"] == select(stage, r["step"])["tokens"]
            and r["supervised"] == select(stage, r["step"])["labels"]
            and math.isfinite(r["loss"])
            for r in rows
        )
        assert load(run / "ckpt" / f"checkpoint-{stop}" / "ready.json")["step"] == stop
        save(run / f"done_{stop}.json", dict(step=stop, stage=stage, time=time.time(), parent=src.name))
