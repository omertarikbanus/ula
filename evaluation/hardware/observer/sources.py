"""Read-only, follow/tail readers for exported observer records.

The readers open files with mode ``"r"`` only.  They never create, truncate,
rename or lock anything, and they touch no device, network, DDS or shared
memory.  A missing or unreadable file becomes an explicit error state, so the
GUI can show it instead of keeping a stale green status.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

from .records import CsvLayout, Frame, frame_from_csv, frame_from_status


@dataclass
class SourceHealth:
    path: str
    ok: bool = False
    error: Optional[str] = None
    last_arrival: Optional[float] = None
    last_sample_t: Optional[float] = None
    samples: int = 0
    malformed: int = 0
    last_mtime: Optional[float] = None
    rotated: bool = False


@dataclass
class PollResult:
    frames: List[Frame] = field(default_factory=list)
    reset: bool = False


class _Tail:
    """Shared byte-offset tail with rotation detection."""

    def __init__(self, path: str):
        self.path = path
        self.offset = 0
        self._file = None
        self._header_done = False
        self._open_error: Optional[str] = None

    def _open(self) -> bool:
        if self._file is not None:
            return True
        try:
            self._file = open(self.path, "r", errors="replace")
        except OSError as exc:
            # Keep the reason: a file that exists but cannot be read (mode,
            # permissions, a directory, a vanished mount) must surface as
            # UNAVAILABLE with the OS error, not as an empty-but-healthy tail.
            self._file = None
            self._open_error = f"{self.path}: {exc.strerror or exc}"
            return False
        self._open_error = None
        return True

    def _check_rotation(self) -> bool:
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return False
        if size < self.offset:
            self.close()
            self.offset = 0
            self._header_done = False
            return True
        return False

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def read_lines(self, limit: int = 20000) -> List[str]:
        if not self._open():
            return []
        lines: List[str] = []
        try:
            for _ in range(limit):
                line = self._file.readline()
                if not line:
                    break
                if not line.endswith("\n"):
                    # A partially written last line: rewind and retry later.
                    self._file.seek(self.offset)
                    break
                self.offset += len(line.encode("utf-8", "replace"))
                lines.append(line)
        except OSError:
            return lines
        return lines


class CsvTelemetrySource:
    """Follow the controller's exported CSV log (the simulation run)."""

    def __init__(self, path: str):
        self.path = path
        self.health = SourceHealth(path)
        self._tail = _Tail(path)
        self._layout: Optional[CsvLayout] = None

    def poll(self, now: float) -> PollResult:
        result = PollResult()
        try:
            mtime = os.path.getmtime(self.path)
        except OSError as exc:
            self.health.ok = False
            self.health.error = f"{self.path}: {exc.strerror or exc}"
            return result
        if not self._tail._open():
            # The path stats fine but cannot be opened (permission denied, a
            # directory, a mount that went away): report the real reason.
            self.health.ok = False
            self.health.error = self._tail._open_error or f"{self.path}: unreadable"
            return result
        self.health.ok = True
        self.health.error = None
        self.health.last_mtime = mtime
        if self._tail._check_rotation():
            self._layout = None
            self.health.rotated = True
            result.reset = True

        lines = self._tail.read_lines()
        for line in lines:
            line = line.rstrip("\r\n")
            if not line:
                continue
            try:
                if self._layout is None:
                    self._layout = CsvLayout(next(csv.reader([line])))
                    continue
                row = next(csv.reader([line]))
                frame = frame_from_csv(self._layout, row)
            except (ValueError, IndexError, csv.Error):
                frame = None
            if frame is None:
                self.health.malformed += 1
                continue
            result.frames.append(frame)
        if result.frames:
            self.health.samples += len(result.frames)
            self.health.last_arrival = now
            self.health.last_sample_t = result.frames[-1].t
        elif not lines and self.health.samples and mtime < now - 2.0:
            # The file exists and was parsed but is not advancing.
            self.health.error = None
        return result

    def close(self) -> None:
        self._tail.close()


class StatusStreamSource:
    """Follow the optional operator-status JSONL export."""

    def __init__(self, path: str, demo_default: bool = False):
        self.path = path
        self.demo_default = demo_default
        self.health = SourceHealth(path)
        self._tail = _Tail(path)

    def poll(self, now: float) -> PollResult:
        result = PollResult()
        try:
            mtime = os.path.getmtime(self.path)
        except OSError as exc:
            self.health.ok = False
            self.health.error = f"{self.path}: {exc.strerror or exc}"
            return result
        if not self._tail._open():
            # The path stats fine but cannot be opened (permission denied, a
            # directory, a mount that went away): report the real reason.
            self.health.ok = False
            self.health.error = self._tail._open_error or f"{self.path}: unreadable"
            return result
        self.health.ok = True
        self.health.error = None
        self.health.last_mtime = mtime
        if self._tail._check_rotation():
            result.reset = True
            self.health.rotated = True

        for line in self._tail.read_lines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                self.health.malformed += 1
                self.health.error = f"{self.path}: bad JSON line ({exc.msg})"
                continue
            frame, error = frame_from_status(
                obj, demo_default=self.demo_default)
            if frame is None:
                self.health.malformed += 1
                self.health.error = f"{self.path}: {error}"
                continue
            result.frames.append(frame)
        if result.frames:
            self.health.samples += len(result.frames)
            self.health.last_arrival = now
            self.health.last_sample_t = result.frames[-1].t
        return result

    def close(self) -> None:
        self._tail.close()
