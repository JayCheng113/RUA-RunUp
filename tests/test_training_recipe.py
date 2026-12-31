"""CPU training checks that use only temporary local fixtures."""

import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data_process.plan import make_plan
from train.recipe import REPO, reference_rate


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj) + "\n")


def language_fixture(work):
    root = work / "data/language"
    row = dict(sample_id="example", step=1, types=["target"])
    write(
        root / "language.jsonl",
        dict(row, messages=[{"role": "user"}, {"role": "assistant"}], loss_message_indices=[1]),
    )
    with gzip.open(root / "language.masked.jsonl.gz", "wt") as f:
        print(json.dumps(dict(row, input_ids=[2, 4, 5], labels=[-100, 4, 5])), file=f)
    write(
        root / "language.json", dict(batches=[dict(step=1, actions=1, input_tokens=3, supervised_tokens=2)])
    )


def prepare(work, stages):
    root = work / "data/plans"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    offsets = {}
    for stage in stages:
        part = []
        for i, answers in enumerate((2, 1, 1)):
            key = f"{stage}-{i}"
            part.append(
                dict(
                    id=key,
                    phase=1,
                    part=stage,
                    kind="policy",
                    tokens=320,
                    labels=20 * answers,
                    n=answers,
                    images=1,
                )
            )
            offsets[key] = [[270, 290], [300, 320]][:answers]
        rows.extend(part)
        export = work / "data/export" / (stage + ".jsonl")
        write(export, dict(part=stage))
        digest = hashlib.sha256(export.read_bytes()).hexdigest()
        write(root / (stage + "_batches.json"), make_plan(part, stage, digest, capacity=3))
    (root / "lengths.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with gzip.open(root / "positions.json.gz", "wt") as f:
        json.dump(offsets, f)
    return rows, offsets


class TrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.env = dict(os.environ, WORK_DIR=tmp.name, PYTHONDONTWRITEBYTECODE="1")

    def command(self, *args, expect_ok=True):
        p = subprocess.run(args, cwd=REPO, env=self.env, text=True, capture_output=True)
        if expect_ok:
            self.assertEqual(p.returncode, 0, p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0)
        return p.stdout

    def inspect(self, *args):
        out = self.command(sys.executable, "-B", "-m", "train", *args)
        self.assertIn("Dry run only", out)
        return json.JSONDecoder().raw_decode(out)[0]

    def test_config_only(self):
        for stage, updates in [("language", 32), ("visual", 64), ("sft", 2560)]:
            row = self.inspect(stage)
            self.assertEqual(row["updates"], [1, updates])
            self.assertEqual(row["answers"], 64 * updates)
        self.assertEqual(
            self.inspect("sft")["checkpoints"],
            [32, 96, 256, 640, 1024, 1536, 2048, 2560],
        )
        self.assertEqual(reference_rate("sft", 52), 7e-6)
        self.assertEqual(reference_rate("sft", 640), 7e-6)
        self.assertAlmostEqual(reference_rate("sft", 1024), 1e-6, places=14)
        self.assertAlmostEqual(reference_rate("visual", 64), 1e-6, places=14)
        self.assertFalse(list(self.work.iterdir()))

    def test_scripts_default_to_dry_run(self):
        for path in (
            "run_language.sh",
            "run_visual.sh",
            "prepare_features.sh",
            "run_sft.sh",
        ):
            out = self.command("bash", str(REPO / "train" / path))
            self.assertIn("Dry run only", out)
        self.assertFalse(list(self.work.iterdir()))

    def test_recovery_is_explicit_and_dry_by_default(self):
        self.command(
            sys.executable,
            "-B",
            "-m",
            "train",
            "sft",
            "--recover",
            expect_ok=False,
        )
        self.inspect("sft", "--resume", "256", "--recover")
        self.assertFalse(list(self.work.iterdir()))

    def test_language_only(self):
        language_fixture(self.work)
        self.command(sys.executable, "-B", "-m", "train.audit", "--inputs")
        self.assertEqual(self.inspect("language")["answers"], 1)
        for flag in ("--resume", "--until"):
            self.command(sys.executable, "-B", "-m", "train", "language", flag, "1", expect_ok=False)

    def test_sft_only_and_short_update(self):
        prepare(self.work, ["sft"])
        self.command(sys.executable, "-B", "-m", "train.audit", "--plans")
        row = self.inspect("sft", "--init-model", str(self.work / "model"))
        self.assertEqual(row["updates"], [1, 5])
        self.assertEqual(row["answers"], 11)
        self.assertEqual(self.inspect("sft", "--resume", "2")["lr_first"], 1e-6)

    def test_sft_follows_visual_course(self):
        prepare(self.work, ["visual", "sft"])
        args = self.command(sys.executable, "-B", "-m", "train", "sft")
        self.assertIn("/midtrain/visual/ckpt/checkpoint-2", args)
        self.assertEqual(self.inspect("visual")["answers"], 4)
        self.command(sys.executable, "-B", "-m", "train.audit", "--plans")

    def test_resume_requires_the_same_plan_and_token_manifest(self):
        prepare(self.work, ["sft"])
        for name in [
            "cache/tokens/manifest.json",
            "cache/tokens/images.json",
            "cache/vision/index.json",
            "models/Qwen3.5-4B/config.json",
            "models/Qwen3.5-4B/tokenizer_config.json",
        ]:
            write(self.work / name, {})
        for rank in range(8):
            write(
                self.work / f"cache/vision/checked{rank}.json",
                {"encoder": "sample", "shard_sha256": hashlib.sha256(bytes([rank])).hexdigest()},
            )
        setup = """
from train.checkpoints import commit_checkpoint
from train.recipe import run_path, save, select, signature
run=run_path("visual_sft")
ck=run/"ckpt/checkpoint-1"
ck.mkdir(parents=True)
save(ck/"course_state.json",dict(stage="visual_sft",step=1,signature=signature(),next=select("visual_sft",2)))
save(ck/"trainer_state.json",dict(global_step=1))
(ck/"latest").write_text("global_step1")
tag=ck/"global_step1"
tag.mkdir()
for i in range(8):
    (tag/f"rank_{i}_optim_states.pt").write_bytes(b"optimizer")
    (ck/f"rng_state_{i}.pth").write_bytes(b"rng")
(tag/"mp_rank_00_model_states.pt").write_bytes(b"metadata")
for f in ["config.json","tokenizer.json","tokenizer_config.json","processor_config.json"]:
    save(ck/f,{})
for f in ["model.safetensors","scheduler.pt"]:
    (ck/f).write_bytes(b"fixture")
commit_checkpoint(ck,"visual_sft",1,next_lr=select("visual_sft",2)["lr"])
save(run/"steps.jsonl",dict(step=1,stage="visual_sft",lr=select("visual_sft",1)["lr"]))
"""
        check = 'from train.__main__ import check_run; check_run("visual_sft", 1)'
        self.command(sys.executable, "-B", "-c", setup)
        self.command(sys.executable, "-B", "-c", check)
        path = self.work / "cache/vision/checked1.json"
        saved = path.read_bytes()
        write(path, {"encoder": "sample", "shard_sha256": hashlib.sha256(b"changed").hexdigest()})
        self.command(sys.executable, "-B", "-c", check, expect_ok=False)
        path.write_bytes(saved)
        write(self.work / "cache/tokens/manifest.json", {"different": "content"})
        self.command(sys.executable, "-B", "-c", check, expect_ok=False)

    def test_reject_wrong_count(self):
        prepare(self.work, ["visual"])
        path = self.work / "data/plans/visual_batches.json"
        plan = json.loads(path.read_bytes())
        plan["steps"][0]["answers"] += 1
        write(path, plan)
        self.command(sys.executable, "-B", "-m", "train.audit", "--plans", expect_ok=False)


if __name__ == "__main__":
    unittest.main()
