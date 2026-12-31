"""Offline tests of the reference, timing boundaries and demo frame clock."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from eval.latency import DRAWER, points, reference, sample, summarize
from eval.latency_engine import schedule
from eval.latency_media import timeline
from eval.protocol import PANELS, ROOT, panel


class SingleSession(unittest.TestCase):
    def test_exact_reference(self):
        starts = reference()
        self.assertEqual(len(starts), 80)
        self.assertEqual(sum(r["n"] for r in starts), 1299)
        rows = [r for s in starts for r in s["points"]]
        report = summarize(rows)
        self.assertEqual(report["decisions"], 320)
        self.assertEqual(report["identical_token_sequences"], 309)
        self.assertAlmostEqual(report["decision_ms"]["mean"], 691.8969984375)
        self.assertAlmostEqual(report["decision_ms"]["p95"], 792.3169)
        self.assertEqual(points(11), (0, 2, 5, 10))
        with self.assertRaises(ValueError):
            points(3)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            summarize(rows[:-1] + rows[:1])
        with self.assertRaises(ValueError):
            summarize([dict(rows[0], request_ms=0), *rows[1:]])

    def test_history_order(self):
        starts = reference()
        probes, sweep = schedule(starts)
        self.assertEqual(
            [s["sample"].split("-")[0] for s in probes], ["spatial", "object", "goal", "long"]
        )
        self.assertEqual(sweep, schedule(starts)[1])
        self.assertNotEqual(sweep, starts)
        self.assertCountEqual(sweep, starts)
        self.assertNotIn(0, [r["index"] for r in starts])

    def test_drawer(self):
        self.assertEqual(sample(panel(PANELS / "libero_all.json")[DRAWER]), "long-03-07")
        turns = [
            dict(decision_ms=70, executed=2, steps_before=0),
            dict(decision_ms=70, executed=1, steps_before=2),
        ]
        self.assertEqual(timeline(turns), [0, 0, 1, 2, 2, 2, 3])
        for delta in (
            {"decision_ms": -1},
            {"decision_ms": float("nan")},
            {"steps_before": 1},
            {"executed": -1},
        ):
            with self.assertRaises(ValueError):
                timeline([dict(turns[0], **delta)])

    def test_offline_previews(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "workspace directory"
            env = dict(
                HOME=tmp,
                PATH=os.environ["PATH"],
                WORK_DIR=str(work),
                CUDA_VISIBLE_DEVICES="",
                HF_HUB_OFFLINE="1",
            )

            def run(script, *args):
                return subprocess.run(
                    ["bash", str(ROOT / "eval" / script), *args],
                    capture_output=True,
                    env=env,
                    cwd=tmp,
                    timeout=20,
                )

            for cmd in ("benchmark_latency.sh", "run_demo.sh"):
                first = run(cmd)
                self.assertEqual(first.returncode, 0, first.stderr)
                self.assertEqual(first.stdout, run(cmd, "--dry-run").stdout)
                info = json.loads(first.stdout)
                self.assertTrue(info["dry_run"])
                self.assertEqual(info["in_flight"], 1)
                self.assertEqual(info["temperature"], 0)
                self.assertFalse(info["thinking"])
                self.assertNotEqual(run(cmd, "--run", "--dry-run").returncode, 0)
                self.assertNotIn("checkpoint", info["checks"])
                env["MODEL"] = str(work / "missing")
                self.assertNotEqual(run(cmd, "--dry-run").returncode, 0)
                del env["MODEL"]
                for inherited in ("-1", "256"):
                    env["EVAL_STEP"] = inherited
                    isolated = run(cmd, "--dry-run")
                    self.assertEqual(isolated.returncode, 0, isolated.stderr)
                    self.assertEqual(json.loads(isolated.stdout)["step"], 2560)
                del env["EVAL_STEP"]
            self.assertEqual(
                json.loads(run("benchmark_latency.sh", "--summarize").stdout)["decisions"], 320
            )
            self.assertNotEqual(run("run_demo.sh", "--download").returncode, 0)
            self.assertNotEqual(run("benchmark_latency.sh", "--render").returncode, 0)
            self.assertFalse(work.exists())


if __name__ == "__main__":
    unittest.main()
