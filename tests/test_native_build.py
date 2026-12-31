"""Check the source-build guards without network access or an installed GPU stack."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_native, install_cuda


class NativeBuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.venv = self.root / "training"
        self.venv.mkdir()

    def test_archive_integrity_before_extraction(self):
        payload = b"archive"
        (self.root / "archive").write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        with patch.object(install_cuda.subprocess, "run") as call:
            self.assertEqual(
                install_cuda.download(self.root, "folder/archive", digest), self.root / "archive"
            )
            self.assertEqual(call.call_args.args[0][-1], install_cuda.URL + "folder/archive")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                install_cuda.download(self.root, "folder/archive", "0" * 64)

    def test_installer_preserves_existing_toolkit(self):
        with (
            patch.object(install_cuda.platform, "system", return_value="Linux"),
            patch.object(install_cuda.platform, "machine", return_value="x86_64"),
            patch.object(install_cuda, "download") as download,
        ):
            with self.assertRaises(FileExistsError):
                install_cuda.install(self.venv)
            download.assert_not_called()

    def test_symlink_cannot_disguise_an_external_extension(self):
        lib = self.root / "flash_attn_2_cuda.so"
        lib.touch()
        alias = self.venv / lib.name
        alias.symlink_to(lib)
        with self.assertRaisesRegex(RuntimeError, "outside training environment"):
            check_native.local_file(alias, self.venv)

    def test_driver_is_allowed_but_host_runtime_is_rejected(self):
        driver = "001-002 r-xp 00000000 00:00 0 /usr/lib/libcuda.so.1\n"
        runtime = self.venv / "libcudart.so.13"
        runtime.touch()
        line = f"002-003 r-xp 00000000 00:00 0 {runtime}\n"
        with patch.object(Path, "read_text", return_value=driver + line):
            libs = check_native.mapped_libraries(self.venv)
            self.assertEqual(libs["driver_exemptions"], ["libcuda.so.1"])
            self.assertEqual(libs["environment_libraries"], ["libcudart.so.13"])
        host = self.root / "libcudart.so.13"
        runtime.rename(host)
        with patch.object(Path, "read_text", return_value=line.replace(str(runtime), str(host))):
            with self.assertRaisesRegex(RuntimeError, "outside training environment"):
                check_native.mapped_libraries(self.venv)
