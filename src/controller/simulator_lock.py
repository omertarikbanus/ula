"""Neutral singleton lock shared by evaluation and autotuning launch paths."""

from __future__ import annotations

import fcntl
import json
import os
import socket
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


QUADCONTROL_DIR = Path(__file__).resolve().parent
DEFAULT_SIMULATOR_LOCK = QUADCONTROL_DIR / "data" / "current" / ".simulator.lock"
SIMULATOR_LOCK_HELD_ENV = "QUADCONTROL_SIMULATOR_LOCK_HELD"


class LockBusyError(RuntimeError):
    """The singleton simulator resource is held by another process."""


@dataclass(frozen=True)
class LockOwner:
    pid: int
    hostname: str
    started_utc: str
    command: tuple[str, ...]
    purpose: str

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["command"] = list(self.command)
        return value


class SimulatorLock:
    """Nonblocking advisory lock for simulator, UDP port, and global CSV."""

    def __init__(
        self,
        path: str | Path = DEFAULT_SIMULATOR_LOCK,
        *,
        purpose: str = "simulation",
        command: Sequence[str] | None = None,
    ) -> None:
        self.path = Path(path).resolve()
        self.owner = LockOwner(
            pid=os.getpid(),
            hostname=socket.gethostname(),
            started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            command=tuple(command if command is not None else sys.argv),
            purpose=purpose,
        )
        self._stream: Any = None
        self._previous_held_env: str | None = None

    def acquire(self) -> "SimulatorLock":
        if self._stream is not None:
            raise RuntimeError(f"lock is already acquired by this object: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.seek(0)
            owner = stream.read().strip() or "owner metadata unavailable"
            stream.close()
            raise LockBusyError(f"simulator lock busy at {self.path}: {owner}") from exc
        stream.seek(0)
        stream.truncate()
        json.dump(self.owner.to_dict(), stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        self._stream = stream
        self._previous_held_env = os.environ.get(SIMULATOR_LOCK_HELD_ENV)
        os.environ[SIMULATOR_LOCK_HELD_ENV] = str(self.path)
        return self

    def release(self) -> None:
        if self._stream is None:
            return
        stream = self._stream
        self._stream = None
        if self._previous_held_env is None:
            os.environ.pop(SIMULATOR_LOCK_HELD_ENV, None)
        else:
            os.environ[SIMULATOR_LOCK_HELD_ENV] = self._previous_held_env
        self._previous_held_env = None
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()

    def __enter__(self) -> "SimulatorLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.release()
