"""Hashing and crash-safe file writes.

These helpers replace the copies that grew inside individual experiment
scripts (``read_json``, ``digest``, ``atomic_bytes``, ``atomic_json``).
Writes go to a temporary file, are flushed to disk, and then replace the
target in one step, so an interrupted run never leaves a half-written file.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

# Windows reports a file held by another process (antivirus, indexer, Explorer
# preview) as a sharing violation (32) or lock violation (33). Both are usually
# transient, so replacing the file is retried with a short backoff.
_TRANSIENT_WINERRORS = (32, 33)
_REPLACE_ATTEMPTS = 9

_CHUNK_BYTES = 1 << 20


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(content: bytes) -> str:
    """Return the SHA-256 hex digest of in-memory bytes."""
    return hashlib.sha256(content).hexdigest()


def json_bytes(value: Any) -> bytes:
    """Serialise ``value`` the way all run records are stored: sorted, indented, UTF-8."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write ``content`` to ``path`` so readers see either the old or the new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            last = attempt == _REPLACE_ATTEMPTS - 1
            if getattr(error, "winerror", None) not in _TRANSIENT_WINERRORS or last:
                raise
            time.sleep(min(0.1 * 2**attempt, 1.0))


def atomic_write_json(path: Path, value: Any) -> str:
    """Atomically write ``value`` as JSON and return the SHA-256 of the written bytes."""
    content = json_bytes(value)
    atomic_write_bytes(path, content)
    return sha256_bytes(content)
