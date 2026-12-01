"""Durable time and disk budget for long, resumable runs.

A run reserves time in a ledger *before* it spends it, one minute ahead.
If the process is killed, the reserved minute stays charged, so resuming
can never exceed the approved cap. A run stops cleanly at the next saved
boundary when the session limit is reached or a ``pause.request`` file
appears in its work directory.

This is the general form of the ``Budget`` class used by the SAI experiment
launchers in ``scripts/``.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

from .io import atomic_write_bytes, atomic_write_json, read_json, sha256_file

PAUSE_FILE = "pause.request"
LEDGER_FILE = "budget-ledger.json"
RESERVE_SECONDS = 60.0
MIN_FREE_DISK_BYTES = 128 * 2**20


class StopRun(Exception):
    """Raised to stop a run at a point from which it can be resumed."""


class RunBudget:
    """Track wall time and cache bytes for one run directory.

    Args:
        work: run directory; holds the ledger, the pause file and ``cache/``.
        budget_file: approved budget config. Its hash is recorded in the
            ledger, and a resume with a changed budget is refused.
        runtime_cap_seconds: total time allowed across all sessions.
        cache_cap_bytes: total size allowed under ``work / "cache"``.
        session_minutes: optional limit for this session only.
    """

    def __init__(self, work: Path, budget_file: Path, runtime_cap_seconds: float,
                 cache_cap_bytes: int, session_minutes: float | None = None):
        self.work = Path(work)
        self.ledger = self.work / LEDGER_FILE
        self.budget_sha256 = sha256_file(budget_file)
        self.cap = float(runtime_cap_seconds)
        self.cache_cap = int(cache_cap_bytes)
        self.prior = 0.0
        if self.ledger.exists():
            record = read_json(self.ledger)
            if record["budget_sha256"] != self.budget_sha256:
                raise ValueError("Approved budget changed since the run started")
            self.prior = float(record["charged_seconds"])
        self.started = time.monotonic()
        self.session_limit = session_minutes * 60 if session_minutes else math.inf
        self.reserved = 0.0
        cache = self.work / "cache"
        self.cache_used = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()) if cache.exists() else 0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    @property
    def charged_seconds(self) -> float:
        return self.prior + self.elapsed

    def _write(self, seconds: float) -> None:
        atomic_write_json(self.ledger, {"budget_sha256": self.budget_sha256, "charged_seconds": seconds})

    def check(self, boundary: bool = False) -> None:
        """Raise :class:`StopRun` if a limit is reached; extend the reservation otherwise.

        Pass ``boundary=True`` only where all work so far is saved: session
        limits and pause requests are honoured only there.
        """
        elapsed = self.elapsed
        if self.prior + elapsed >= self.cap:
            raise StopRun(f"{self.cap / 3600:g}-hour budget reached")
        if self.cache_used > self.cache_cap:
            raise StopRun(f"Existing cache exceeds {self.cache_cap / 2**30:g} GiB")
        if boundary and ((self.work / PAUSE_FILE).exists() or elapsed >= self.session_limit):
            raise StopRun("Paused at a saved boundary")
        if elapsed >= self.reserved:
            self.reserved = min(elapsed + RESERVE_SECONDS, self.cap - self.prior)
            self._write(self.prior + self.reserved)

    def close(self) -> None:
        """Replace the reservation with the time actually spent."""
        if self.reserved:
            self._write(self.charged_seconds)

    def cache_write(self, path: Path, content: bytes) -> None:
        """Write a cache file if it fits in the cache budget and on disk."""
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        used = self.cache_used - (temporary.stat().st_size if temporary.exists() else 0)
        if used + len(content) > self.cache_cap:
            raise StopRun(f"{self.cache_cap / 2**30:g} GiB cache budget reached")
        if shutil.disk_usage(self.work).free < len(content) + MIN_FREE_DISK_BYTES:
            raise StopRun("Insufficient free disk space")
        self.check()
        atomic_write_bytes(path, content)
        self.cache_used = used + len(content)
