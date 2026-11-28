"""Writer for the operator snapshot shared with the controller.

The controller reads one latest-sample record from a POSIX shm object
(``/dev/shm/<name>``) through ``OperatorSnapshotReader``; this module is the
only writer in the loopback harness.  The layout below mirrors
``src/controller/include/supervisor/OperatorSnapshot.hh`` field for field and
is pinned by ``evaluation/tests/test_operator_snapshot.py``; change both
together.

Why shm and not DDS: the acceptance path feeds a *scripted* F710 timeline.
It must exercise the controller's real operator path (snapshot adapter ->
arbiter -> Supervisor -> desired state) without pretending the simulator's
joystick is the operator, and without a network topic that a second process
could spoof.  The controller only ever maps the object read-only, and a
missing object reads as "no input", so the failure mode is passive damping.

The seqlock is the same contract the reader implements: ``seq`` is odd while
a write is in progress and even when the record is complete.  A reader that
catches it odd, or that sees it change across its copy, discards the sample.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import platform
import struct
from dataclasses import dataclass

# Field offsets from OperatorSnapshotWire; asserted below and by the tests.
WIRE_FORMAT = "<QIHHQQdffffffHHIQ"
WIRE_SIZE = 80
MAGIC = 0x4F505331  # "OPS1"
VERSION = 1

FLAG_PRESENT = 1 << 0
FLAG_READER_ALIVE = 1 << 1
FLAG_STATE_FRESH = 1 << 2
FLAG_VALID = FLAG_PRESENT | FLAG_READER_ALIVE | FLAG_STATE_FRESH

# Button bits of the Unitree wireless remote (core/RemoteState.hh).
BTN_R1 = 1 << 0
BTN_L1 = 1 << 1
BTN_START = 1 << 2
BTN_SELECT = 1 << 3
BTN_R2 = 1 << 4
BTN_L2 = 1 << 5
BTN_F1 = 1 << 6
BTN_F2 = 1 << 7
BTN_A = 1 << 8
BTN_B = 1 << 9
BTN_X = 1 << 10
BTN_Y = 1 << 11
BTN_UP = 1 << 12
BTN_RIGHT = 1 << 13
BTN_DOWN = 1 << 14
BTN_LEFT = 1 << 15

assert struct.calcsize(WIRE_FORMAT) == WIRE_SIZE, "wire layout changed"


def pack_record(*, seq: int, session: int, sequence: int, t: float, lx: float,
                ly: float, rx: float, ry: float, l2: float, r2: float,
                buttons: int, flags: int = FLAG_VALID) -> bytes:
    """Pack one complete record (seq included for tests and fixtures)."""
    if not 0 <= buttons <= 0xFFFF:
        raise ValueError(f"buttons out of range: {buttons}")
    return struct.pack(WIRE_FORMAT, seq, MAGIC, VERSION, flags, session,
                       sequence, t, lx, ly, rx, ry, l2, r2, buttons, 0, 0, 0)


def pack_body(*, session: int, sequence: int, t: float, lx: float, ly: float,
              rx: float, ry: float, l2: float, r2: float, buttons: int,
              flags: int = FLAG_VALID) -> bytes:
    """Pack the record body (everything after the seqlock word)."""
    return pack_record(seq=0, session=session, sequence=sequence, t=t, lx=lx,
                       ly=ly, rx=rx, ry=ry, l2=l2, r2=r2, buttons=buttons,
                       flags=flags)[8:]


@dataclass(frozen=True)
class OperatorLevels:
    """One decoded operator sample, in the controller's wire convention."""

    session: int
    sequence: int
    t: float
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    l2: float = 0.0
    r2: float = 0.0
    buttons: int = 0
    # False models a source that is present but stale/disconnected: the
    # record is still delivered (new sequence) but carries no usable levels.
    levels_valid: bool = True

    def flags(self) -> int:
        return FLAG_VALID if self.levels_valid else 0


# --- store ordering -------------------------------------------------------
#
# The seqlock only works if the reader can never see the final even sequence
# word before the body it covers.  That needs a release barrier on the writer
# side.  On x86-64 stores become visible in program order (TSO), so no
# instruction is needed; on weakly-ordered CPUs (aarch64 -- the Go2's onboard
# computer) nothing orders plain stores to different addresses, and a reader
# could accept a torn record.
#
# Python cannot emit such a barrier itself, so on those architectures we call
# the compiler runtime's barrier through ctypes.  If no barrier is available
# we refuse to construct the writer: an unproven seqlock must never be used to
# feed a real robot.  Failing closed here costs an error message; failing open
# costs a lying operator input.
_ORDERED_PLAIN_STORES = {"x86_64", "amd64", "i386", "i686", "x86"}


def _load_release_barrier():
    """Return a callable release barrier, or None for a TSO machine."""
    machine = platform.machine().lower()
    if machine in _ORDERED_PLAIN_STORES:
        return lambda: None
    # __ATOMIC_RELEASE from the C memory-order enum.  It must never be 0:
    # 0 is __ATOMIC_RELAXED, which is not a fence at all, and passing it here
    # would return a "barrier" that orders nothing.
    atomic_release = 3
    for lib_name in ("libgcc_s.so.1", "libatomic.so.1", "libc.so.6"):
        try:
            lib = ctypes.CDLL(lib_name)
        except OSError:
            continue
        try:
            fn = lib.__sync_synchronize  # a full barrier: strictly stronger
            fn.restype = None
            fn.argtypes = []
            return fn
        except AttributeError:
            pass
        try:
            fn = lib.__atomic_thread_fence
        except AttributeError:
            continue
        fn.restype = None
        fn.argtypes = [ctypes.c_int]
        return lambda f=fn: f(atomic_release)
    return None


_RELEASE_BARRIER = _load_release_barrier()


class OperatorSnapshotWriter:
    """Creates and owns the shm object the controller maps read-only.

    ``publish`` is the only write path.  It never blocks on a reader: a torn
    read is the reader's job to reject, which is cheaper than a cross-process
    lock on the control tick.
    """

    def __init__(self, name: str) -> None:
        if _RELEASE_BARRIER is None:
            raise RuntimeError(
                f"no release barrier available on {platform.machine()}; the "
                "operator snapshot seqlock cannot be written soundly here. "
                "Run the feeder on an x86-64 host, or provide a barrier "
                "symbol (__sync_synchronize) from the C runtime.")
        if not _valid_name(name):
            raise ValueError(f"invalid operator snapshot name: {name!r}")
        self.name = name
        self._path = os.path.join("/dev/shm", name)
        try:
            os.unlink(self._path)
        except FileNotFoundError:
            pass
        fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, WIRE_SIZE)
            self._map = mmap.mmap(fd, WIRE_SIZE)
        finally:
            os.close(fd)
        self._seq = 0
        self._closed = False

    def publish(self, sample: OperatorLevels) -> None:
        if self._closed:
            raise RuntimeError("writer is closed")
        self._seq += 1
        odd = self._seq | 1  # a write is in progress
        self._map[0:8] = struct.pack("<Q", odd)
        self._map[8:WIRE_SIZE] = pack_body(
            session=sample.session, sequence=sample.sequence, t=sample.t,
            lx=sample.lx, ly=sample.ly, rx=sample.rx, ry=sample.ry,
            l2=sample.l2, r2=sample.r2, buttons=sample.buttons,
            flags=sample.flags())
        _RELEASE_BARRIER()  # body must be visible before the "complete" mark
        self._seq = odd + 1
        self._map[0:8] = struct.pack("<Q", self._seq)

    def clear(self) -> None:
        """Leave a well-formed record with no usable levels.

        Used on teardown so a controller that outlives the feeder sees a
        stale source instead of the last live sample.
        """
        if self._closed:
            return
        self._seq += 1
        odd = self._seq | 1
        self._map[0:8] = struct.pack("<Q", odd)
        self._map[8:WIRE_SIZE] = pack_body(
            session=0, sequence=0, t=0.0, lx=0.0, ly=0.0, rx=0.0, ry=0.0,
            l2=0.0, r2=0.0, buttons=0, flags=0)
        _RELEASE_BARRIER()
        self._seq = odd + 1
        self._map[0:8] = struct.pack("<Q", self._seq)

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.clear()
            self._map.flush()
        finally:
            self._map.close()
            self._closed = True
            try:
                os.unlink(self._path)
            except FileNotFoundError:
                pass

    def __enter__(self) -> "OperatorSnapshotWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _valid_name(name: str) -> bool:
    if not name or len(name) > 200 or name.startswith("/"):
        return False
    return all(c.isalnum() or c in "_-." for c in name)
