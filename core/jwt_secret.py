"""Load the JWT signing secret without storing it in source control."""

import os
import secrets
import tempfile
from pathlib import Path

JWT_SECRET_ENV = "OMNIHERMIT_JWT_SECRET"
DEFAULT_JWT_SECRET_PATH = Path(__file__).resolve().parent.parent / "data" / ".jwt_secret"
_MIN_SECRET_BYTES = 32


def _validate_secret(secret: str, source: str) -> str:
    if len(secret.encode("utf-8")) < _MIN_SECRET_BYTES:
        raise ValueError(f"{source} must contain at least 32 bytes")
    return secret


def _read_secret(path: Path) -> str:
    if os.name == "posix":
        try:
            path.chmod(0o600)
        except OSError as exc:
            raise RuntimeError(f"Unable to restrict permissions on {path}") from exc
    return _validate_secret(path.read_text(encoding="utf-8").strip(), str(path))


def load_jwt_secret(secret_path: Path | None = None) -> str:
    """Return the configured secret, creating a persistent local one if needed."""
    configured = os.environ.get(JWT_SECRET_ENV)
    if configured is not None:
        return _validate_secret(configured.strip(), JWT_SECRET_ENV)

    path = secret_path or DEFAULT_JWT_SECRET_PATH
    if path.exists():
        return _read_secret(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_urlsafe(48)
    descriptor, temp_name = tempfile.mkstemp(prefix=f"{path.name}.", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as secret_file:
            secret_file.write(generated)
        try:
            # Atomically expose only a fully written secret to concurrent processes.
            os.link(temp_path, path)
        except FileExistsError:
            return _read_secret(path)
        return generated
    finally:
        temp_path.unlink(missing_ok=True)
