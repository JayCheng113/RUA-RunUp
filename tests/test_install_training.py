"""Exercise both training installers with CPU-only stubs. Never invoke a live resolver."""

import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from train import verify

ROOT = Path(__file__).resolve().parents[1]


class VersionTests(unittest.TestCase):
    def test_training_lock_and_compatibility(self):
        spec = verify.load(verify.RUNTIME_LOCK)
        pins = verify.training_pins(spec)
        self.assertEqual(len(pins), 113)
        self.assertEqual(spec["profiles"]["data"]["numpy"], "1.26.4")
        self.assertEqual(pins["torch"], "2.11.0+cu130")
        self.assertEqual(pins["flash-attn"], "2.8.3")
        for profile in ("training", "upstream"):
            self.assertEqual(spec["recorded_python"][profile], "3.12.15")
            self.assertEqual(spec["recorded_cuda"][profile], "13.0")
            for key, value in dict(
                numpy="2.2.6", pyarrow="25.0.1", datasets="5.0.1", fsspec="2026.6.0"
            ).items():
                self.assertEqual(value, pins[key])
                self.assertEqual(value, spec["profiles"][profile][key])

    def test_training_always_strict_before_imports(self):
        for profile in ("training", "upstream"):
            with (
                self.subTest(profile=profile),
                patch.object(verify, "installed", return_value=None),
                patch.object(verify, "check_imports") as imports,
                redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as stopped,
            ):
                verify.main(["--runtime", profile, "--imports"])
            self.assertEqual(stopped.exception.code, 1)
            imports.assert_not_called()

    def test_exact_lock_and_patch_level_drift(self):
        pins = verify.training_pins(verify.load(verify.RUNTIME_LOCK))
        with (
            patch.object(verify, "installed", side_effect=pins.get),
            patch.object(verify.platform, "python_version", return_value="3.12.15"),
        ):
            self.assertFalse(verify.runtime_report("training", full=True)["differences"])
            pins["wheel"] = "other"
            self.assertIn("wheel", verify.runtime_report("training", full=True)["differences"])
        with patch.object(verify.platform, "python_version", return_value="3.12.14"):
            self.assertIn("python", verify.runtime_report("upstream")["differences"])

    def test_gpu_guard_precedes_imports(self):
        for exposed in ("", "0,1", "-1"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=exposed), self.assertRaises(ValueError):
                verify.check_imports("training", gpu=True)


class InstallerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name) / "fixture with spaces"
        self.mock = Path(tmp.name) / "tools"
        self.mock.mkdir()
        self.history = Path(tmp.name) / "calls"
        self.env = dict(
            PATH=f"{self.mock}:/bin:/usr/bin",
            LOG=str(self.history),
            WORK_DIR=str(self.work),
            PYTHONPATH="/untrusted",
            CUDA_VISIBLE_DEVICES="2,4",
            STUB=str(self.mock / "python"),
        )
        self.tool(
            "python3",
            '[[ "$1 $2" == "-I -B" && "$3" == *scripts/verify_upstream.py && "$4" == "$WORK_DIR/repo" ]]',
        )
        self.tool("uname", "if [[ $1 == -s ]]; then echo Linux; else echo x86_64; fi")
        self.tool("nvcc", "echo 'Cuda compilation tools, release 13.0, V13.0'")
        self.tool(
            "uv",
            r"""
echo "uv $* (cuda=$CUDA_VISIBLE_DEVICES)" >>"$LOG"
if [[ $1 == venv ]]; then
  mkdir -p "$4/bin"
  cp "$STUB" "$4/bin/python"
elif [[ $1 == pip && $2 == check ]]; then
  exit "${CHECK_EXIT:-0}"
fi""",
        )
        self.tool(
            "python",
            r'''echo "$0 $* (cuda=$CUDA_VISIBLE_DEVICES) (modules=$PYTHONPATH)" >>"$LOG"''',
        )

    def tool(self, name, body):
        path = self.mock / name
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o700)

    def install(self, *args, status=0):
        result = subprocess.run(
            ["bash", "scripts/install.sh", *args], cwd=ROOT, env=self.env, text=True, capture_output=True
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout

    def prepare(self, name=None):
        self.modules = self.work / "repo/3rdparty/verl/src"
        module = self.modules / "verl/utils/tokenizer/__init__.py"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.touch()
        if name:
            path = self.work / "envs" / name / "bin/python"
            path.parent.mkdir(parents=True)
            path.symlink_to(self.mock / "python")

    def test_invalid_cpu_options_stop_before_install(self):
        for target in ("data", "sources", "reference", "dev"):
            for flag in ("--gpu-smoke", "--dry-run", "--no-such-flag"):
                with self.subTest(target=target, flag=flag):
                    self.install(target, flag, status=2)
        self.assertFalse(self.history.exists())

    def test_rejects_upstream_drift_before_installation(self):
        self.prepare()
        self.tool("python3", "exit 11")
        self.install("training", status=11)
        self.assertFalse(self.history.exists())

    def test_dry_run_has_no_side_effects(self):
        for target in ("training", "training-check", "upstream-check"):
            output = self.install(target, "--dry-run")
            self.assertIn("--strict --imports", output)
            self.assertNotIn("--gpu-smoke", output)
        self.assertFalse(self.work.exists())
        self.assertFalse(self.history.exists())

    def test_install_locked_stages_and_check_without_cuda(self):
        self.prepare()
        self.env["RUNUP_TRAIN_ENV"] = str(self.work / "dedicated")
        self.install("training")
        calls = self.history.read_text().splitlines()
        self.assertIn("uv venv --python 3.12.15", calls[0])
        self.assertIn("pyarrow==25.0.1", calls[1])
        self.assertIn("torch==2.11.0+cu130", calls[2])
        self.assertIn("https://download.pytorch.org/whl/cu130", calls[2])
        self.assertIn("--no-build-isolation", calls[3])
        self.assertIn("--no-binary :all: --require-hashes -r train/configs/native-sources.txt", calls[3])
        self.assertIn("uv pip check --python", calls[4])
        self.assertIn("dedicated/bin/python -B -m train.verify", calls[5])
        self.assertIn("--runtime training --strict --imports", calls[5])
        self.assertIn(f"(modules={self.modules})", calls[5])
        self.assertTrue(all("(cuda=)" in line for line in calls))
        self.install("training", status=2)
        self.assertEqual(len(self.history.read_text().splitlines()), 6)

    def test_native_sdists_are_hash_locked_at_the_training_versions(self):
        versions = verify.training_pins(verify.load(verify.RUNTIME_LOCK))
        lock = ROOT / "train/configs/native-sources.txt"
        seen = set()
        for row in lock.read_text().splitlines():
            pin, digest = row.split(" --hash=sha256:")
            name, version = pin.split("==")
            self.assertRegex(digest, "^[0-9a-f]{64}$")
            self.assertEqual(versions[name], version)
            self.assertNotIn(name, seen)
            seen.add(name)
        self.assertEqual(seen, {"flash-attn", "causal-conv1d", "deepspeed"})

    def test_upstream_overlay_and_single_gpu_opt_in(self):
        self.prepare("verl")
        overlay = self.work / "envs/sft"
        overlay.mkdir()
        self.install("upstream-check", "--gpu-smoke", status=2)
        self.assertFalse(self.history.exists())
        self.env["CUDA_VISIBLE_DEVICES"] = "5"
        self.install("upstream-check", "--gpu-smoke")
        (verify_call,) = self.history.read_text().splitlines()
        self.assertIn("envs/verl/bin/python", verify_call)
        self.assertIn("--runtime upstream --strict --imports --gpu-smoke", verify_call)
        self.assertIn("(cuda=5)", verify_call)
        self.assertIn(f"(modules={overlay}:{self.modules})", verify_call)

    def test_native_wheels_use_only_explicit_local_directory(self):
        self.prepare()
        self.env["RUNUP_KERNEL_WHEELS"] = str(self.work)
        self.install("training")
        calls = self.history.read_text().splitlines()
        self.assertIn(f"--no-index --only-binary :all: --find-links {self.work}", calls[3])
        self.assertIn("flash-attn==2.8.3", calls[3])
        self.assertIn("causal-conv1d==1.7.0", calls[3])
        self.assertIn("deepspeed==0.20.2", calls[4])
        self.assertIn("uv pip check", calls[5])

    def test_dependency_conflicts_stop_verification(self):
        self.prepare("runup-train")
        self.env["CHECK_EXIT"] = "9"
        self.install("training-check", status=9)
        self.assertEqual(len(self.history.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
