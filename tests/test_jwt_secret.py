import os
import stat
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

from jose import jwt


class JwtSecretTests(unittest.TestCase):
    def load_secret(self, path: Path) -> str:
        try:
            from core.jwt_secret import load_jwt_secret
        except ImportError as exc:
            self.fail(f"core.jwt_secret.load_jwt_secret is unavailable: {exc}")
        return load_jwt_secret(path)

    def test_environment_secret_takes_precedence_over_file(self):
        environment_secret = "environment-" + "x" * 40
        file_secret = "file-" + "y" * 40
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".jwt_secret"
            path.write_text(file_secret, encoding="utf-8")
            with patch.dict(
                os.environ,
                {"OMNIHERMIT_JWT_SECRET": environment_secret},
                clear=False,
            ):
                self.assertEqual(environment_secret, self.load_secret(path))
            self.assertEqual(file_secret, path.read_text(encoding="utf-8"))

    def test_missing_environment_generates_persistent_jwt_compatible_secret(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".jwt_secret"
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMNIHERMIT_JWT_SECRET", None)
                first = self.load_secret(path)
                second = self.load_secret(path)

            self.assertEqual(first, second)
            self.assertEqual(first, path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(first.encode("utf-8")), 32)
            token = jwt.encode({"sub": "42"}, first, algorithm="HS256")
            payload = jwt.decode(token, first, algorithms=["HS256"])
            self.assertEqual("42", payload["sub"])

    def test_generated_secrets_are_unique_per_installation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMNIHERMIT_JWT_SECRET", None)
                first = self.load_secret(Path(temp_dir) / "first")
                second = self.load_secret(Path(temp_dir) / "second")
            self.assertNotEqual(first, second)

    def test_short_environment_secret_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".jwt_secret"
            with patch.dict(
                os.environ,
                {"OMNIHERMIT_JWT_SECRET": "too-short"},
                clear=False,
            ):
                with self.assertRaisesRegex(ValueError, "32 bytes"):
                    self.load_secret(path)
            self.assertFalse(path.exists())

    def test_short_persisted_secret_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".jwt_secret"
            path.write_text("too-short", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMNIHERMIT_JWT_SECRET", None)
                with self.assertRaisesRegex(ValueError, "32 bytes"):
                    self.load_secret(path)

    def test_blank_environment_secret_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".jwt_secret"
            with patch.dict(
                os.environ,
                {"OMNIHERMIT_JWT_SECRET": "   "},
                clear=False,
            ):
                with self.assertRaisesRegex(ValueError, "32 bytes"):
                    self.load_secret(path)
            self.assertFalse(path.exists())

    def test_concurrent_first_load_returns_one_complete_secret(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".jwt_secret"
            partial_written = Event()
            allow_finish = Event()
            real_fdopen = os.fdopen
            first_write = True

            class SlowWriter:
                def __init__(self, secret_file):
                    self.secret_file = secret_file

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return self.secret_file.__exit__(*args)

                def write(self, value):
                    self.secret_file.write(value[:40])
                    self.secret_file.flush()
                    partial_written.set()
                    allow_finish.wait(timeout=2)
                    self.secret_file.write(value[40:])
                    return len(value)

            def controlled_fdopen(*args, **kwargs):
                nonlocal first_write
                secret_file = real_fdopen(*args, **kwargs)
                if first_write:
                    first_write = False
                    return SlowWriter(secret_file)
                return secret_file

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMNIHERMIT_JWT_SECRET", None)
                with patch("core.jwt_secret.os.fdopen", controlled_fdopen):
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        writer = pool.submit(self.load_secret, path)
                        try:
                            self.assertTrue(
                                partial_written.wait(timeout=2),
                                "Controlled partial write was not reached",
                            )
                            self.assertFalse(
                                path.exists(),
                                "Partial secret was published at the destination",
                            )
                            reader_result = self.load_secret(path)
                        finally:
                            allow_finish.set()
                        writer_result = writer.result()

            self.assertEqual(writer_result, reader_result)
            self.assertEqual(writer_result, path.read_text(encoding="utf-8"))

    @unittest.skipUnless(os.name == "posix", "POSIX permission bits")
    def test_existing_secret_permissions_are_restricted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / ".jwt_secret"
            path.write_text("permission-" + "z" * 40, encoding="utf-8")
            path.chmod(0o644)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMNIHERMIT_JWT_SECRET", None)
                self.load_secret(path)
            self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))


if __name__ == "__main__":
    unittest.main()
