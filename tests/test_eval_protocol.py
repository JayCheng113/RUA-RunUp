"""Offline protocol tests with synthetic LIBERO rollout records."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval import launch, runtime
from eval.analyze import analyze, outcomes
from eval.cases import select
from eval.protocol import CONFIG, PANELS, ROOT, panel, read, sha


class TestProtocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.small = PANELS / "subset_400.json"
        self.full = PANELS / "libero_all.json"
        self.keys = panel(self.small)

    def write(self, name, rows):
        path = self.work / name
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["suite", "task_id", "trial_id", "success"])
            writer.writerows(rows)
        return path

    def test_upstream_files(self):
        for name in (
            "turborua/envs/system_prompt.md",
            "turborua/envs/libero/environment_prompt.md",
            "turborua/models/qwen3_5/chat_template.jinja",
        ):
            self.assertEqual(sha(ROOT / "third_party/TurboRUA" / name), CONFIG["upstream_sha256"][name])
        full = panel(self.full)
        self.assertEqual(len(self.keys), 400)
        self.assertEqual(len(full), 2000)
        self.assertTrue(set(self.keys) < set(full))

    def test_source_drift(self):
        for name in (
            "turborua/agent_loop/episode.py",
            "turborua/envs/libero/controller.py",
            "turborua/sim/client.py",
            "scripts/gpu_process_variables.sh",
        ):
            self.assertIn(name, CONFIG["upstream_sha256"])
        path = self.work / "episode.py"
        path.write_text("source")
        with patch.dict(CONFIG, upstream_sha256={path.name: sha(path)}):
            launch.verify_upstream(self.work)
            path.write_text("source changed")
            with self.assertRaisesRegex(ValueError, "pinned"):
                launch.verify_upstream(self.work)

    def test_pipeline_panel_isolation(self):
        env = dict(
            PATH=os.environ["PATH"], WORK_DIR=str(self.work), EPISODES=str(self.small), EVAL_STEP="256"
        )
        result = subprocess.check_output(
            ["bash", str(ROOT / "train/run_pipeline.sh"), "eval", "--dry-run"],
            env=env,
            cwd=self.work,
            text=True,
        )
        self.assertIn('"episodes": 2000', result)
        self.assertNotIn('"requested_step_unverified": 256,', result)
        self.assertFalse((self.work / "eval").exists())

    def test_direct_launcher_ignores_inherited_panel(self):
        env = dict(PATH=os.environ["PATH"], EPISODES=str(self.small))
        result = subprocess.check_output(
            [sys.executable, "-B", "-m", "eval.launch", "--dry-run"],
            cwd=ROOT,
            env=env,
        )
        self.assertEqual(json.loads(result)["episodes"], 2000)

    def test_csv_recount(self):
        path = self.write("outcomes.csv", ((*k, int(i < 4)) for i, k in enumerate(reversed(self.keys))))
        task_csv = self.work / "tasks.csv"
        args = [
            sys.executable,
            "-B",
            "-m",
            "eval.analyze",
            "--panel",
            "400",
            "--candidate",
            str(path),
            "--task-csv",
            str(task_csv),
        ]
        report = json.loads(subprocess.check_output(args, cwd=ROOT, text=True))
        self.assertEqual(report["source"], "csv_recount")
        self.assertEqual(report["overall"]["successes"], 4)
        self.assertEqual(sum(s["episodes"] for s in report["suites"].values()), 400)
        self.assertEqual(len(task_csv.read_text().splitlines()), 41)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analyze(self.small, self.work)

    def test_reject_modified_archive(self):
        path = self.work / "results.jsonl"
        path.write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "pinned"):
            analyze(self.full, path)

    def test_invalid_outcomes(self):
        bad = self.work / "other.json"
        bad.write_bytes(self.small.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Unknown evaluation panel"):
            panel(bad)
        k = self.keys[0]
        for rows, error in [
            ([(*k, 1), (*k, 0)], "duplicate"),
            ([(*k, 1)], "missing"),
            ([(*k, "false")], "non-binary"),
            ([(*k, 1, 0)], "row width"),
        ]:
            path = self.write("bad.csv", rows)
            with self.assertRaisesRegex(ValueError, error):
                outcomes(path, self.keys)

    def prepare(self, cases=None):
        self.episodes = self.full if cases else self.small
        self.cases = cases
        self.spec = select(cases, panel(self.episodes))
        self.checked = dict(
            models={"1": {"sha": "a" * 64, "step": 1, "parts": {"model.safetensors": "a" * 64}}},
            episodes=sha(self.episodes),
            settings=CONFIG,
            versions=CONFIG["versions"],
        )
        if self.spec:
            self.checked["selection"] = self.spec
        config = patch.multiple(runtime, RUN=self.work, EPISODES=self.episodes)
        config.start()
        self.addCleanup(config.stop)
        runtime.official.cache_clear()
        self.addCleanup(runtime.official.cache_clear)
        (self.work / "1").mkdir()
        runtime.save(self.work / "checked.json", self.checked)
        self.todo = runtime.begin(1)

    def complete_case(self, i, success=False):
        dest = runtime.target(1, i)
        env = runtime.official()[i]
        event = dict(env=env, uid=f"episode-{i}")
        runtime.save(dest / "turn_stats.json", [dict(answer=11, thinking=0, sec=1)])
        runtime.save(
            dest / "native.json",
            dict(
                **event,
                success=success,
                done=True,
                chunk_rewards=[int(success)],
                executed_steps=5,
                actions=[0] * 5,
                num_chunks=1,
            ),
        )
        (dest / "actions.jsonl").write_text(
            json.dumps(dict(**event, action=None, success=False))
            + "\n"
            + json.dumps(dict(**event, action={}, executed=5, success=success))
            + "\n"
        )
        row = dict(
            **env,
            uid=event["uid"],
            turns=1,
            answer_tokens=11,
            generation_seconds=1.0,
            index=i,
            model="1",
            model_sha="a" * 64,
            success=success,
            requests=1,
            raw_tokens=11,
            native_steps=5,
            temperature=0.0,
            thinking=False,
            thinking_tokens=0,
            assistant_turns=1,
            mode=runtime.MODE,
            reason="env",
            seconds=2,
        )
        runtime.commit(1, 0, i, row)

    def test_resume_only_unfinished_cases(self):
        self.prepare("0,501,1320")
        first = runtime.claim(1, 0)
        timeout = runtime.claim(1, 1)
        crash = runtime.claim(1, 2)
        self.complete_case(first)
        runtime.interrupted(1, timeout, "TimeoutError")
        self.assertEqual(set(runtime.begin(1)), {timeout, crash})
        for i, reason in [(timeout, "TimeoutError"), (crash, "missing_completion_on_resume")]:
            self.assertEqual(read(runtime.target(1, i) / "attempts.json")[0]["reason"], reason)
        for _ in range(2):
            self.complete_case(runtime.claim(1, 0))
        self.assertEqual(runtime.begin(1), [])
        runtime.finish(1, emit=False)
        report = analyze(self.full, self.work, cases=self.cases)
        self.assertEqual(report["overall"]["successes"], 0)
        self.assertEqual(report["attempts"], 5)
        self.assertEqual(report["source"], "verified_run")
        self.assertFalse((self.work / "complete.json").exists())
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            analyze(self.full, self.work, cases="0")
        (runtime.target(1, first) / "result.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing committed"):
            runtime.begin(1)

    def test_finished_attempt_without_result_blocks_resume_before_run_completion(self):
        self.prepare("0,501")
        pending = runtime.claim(1, 1)
        (runtime.target(1, pending) / "actions.jsonl").write_text('{"action":')
        queue = self.work / "1/queue.json"
        stale_queue = queue.read_bytes()
        i = runtime.claim(1, 0)
        self.complete_case(i, success=False)
        result = runtime.target(1, i) / "result.json"
        receipt = result.read_bytes()
        runtime.interrupted(1, i, "TimeoutError")
        self.assertFalse(runtime.verified(1)[0]["success"])
        result.unlink()
        evidence = {p: p.read_bytes() for p in (self.work / "1").glob("case-*/*")}
        current_queue = queue.read_bytes()

        with self.assertRaisesRegex(ValueError, "Missing committed result.json"):
            runtime.begin(1)
        self.assertEqual(queue.read_bytes(), current_queue)
        with self.assertRaisesRegex(ValueError, "Missing committed result.json"):
            runtime.interrupted(1, i, "TimeoutError")
        queue.write_bytes(stale_queue)
        with self.assertRaisesRegex(ValueError, "Missing committed result.json"):
            runtime.claim(1, 1)
        self.assertEqual(queue.read_bytes(), stale_queue)
        self.assertEqual({p: p.read_bytes() for p in (self.work / "1").glob("case-*/*")}, evidence)

        result.write_bytes(receipt)
        self.assertEqual(runtime.begin(1), [pending])
        self.assertFalse(runtime.verified(1)[0]["success"])

    def test_trace_change_blocks_resume(self):
        self.prepare("17")
        i = runtime.claim(1, 0)
        self.complete_case(i)
        dest = runtime.target(1, i)
        for name in ("attempts.json", "native.json", "turn_stats.json", "actions.jsonl", "result.json"):
            with self.subTest(file=name):
                path = dest / name
                original = path.read_bytes()
                path.write_bytes(original[:8])
                with self.assertRaisesRegex(ValueError, "Corrupt committed"):
                    runtime.begin(1)
                path.write_bytes(original)
        native = read(dest / "native.json")
        native["actions"][2] = 1
        runtime.save(dest / "native.json", native)
        with self.assertRaisesRegex(ValueError, "checksum"):
            runtime.begin(1)

    def test_subset_exports(self):
        self.prepare("1750")
        self.complete_case(runtime.claim(1, 0), True)
        runtime.finish(1, emit=False)
        path = self.work / "subset-outcomes.csv"
        self.assertEqual(analyze(self.full, path, cases="1750")["overall"]["success_pct"], 100)
        path.write_text(path.read_text().replace(",1750,", ",1749,"))
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            analyze(self.full, path, cases="1750")
        with self.assertRaisesRegex(ValueError, "digest"):
            analyze(self.full, self.work, cases="1750")

    def test_complete_panel_cross_checks(self):
        self.prepare()
        for position in range(len(self.todo)):
            self.complete_case(runtime.claim(1, 0), position < 4)
        runtime.finish(1, emit=False)
        self.assertEqual(analyze(self.small, self.work)["overall"]["successes"], 4)
        complete = self.work / "complete.json"
        receipt = read(complete)
        for field, value in (
            ("success", 5),
            ("checkpoint_step", 2),
            ("state", "pending"),
            ("panel_sha256", "b" * 64),
            ("model_sha", "c" * 64),
            ("attempts", 500),
        ):
            with self.subTest(field=field):
                runtime.save(complete, dict(receipt, **{field: value}))
                with self.assertRaises(ValueError):
                    analyze(self.small, self.work)
        runtime.save(complete, receipt)
        path = self.work / "outcomes.csv"
        path.write_text(path.read_text().replace(",0\n", ",1\n", 1))
        with self.assertRaisesRegex(ValueError, "digest"):
            analyze(self.small, self.work)
        runtime.save(complete, dict(receipt, outcomes_sha256=sha(path)))
        with self.assertRaisesRegex(ValueError, "episode records"):
            analyze(self.small, self.work)


if __name__ == "__main__":
    unittest.main()
