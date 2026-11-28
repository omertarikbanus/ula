"""Tests for the operator snapshot writer.

The layout is pinned twice: against the C++ header text (so a field reorder in
either language fails here) and by round-tripping through the writer's own
packer.  A cross-language check would need the controller binary; that lives
in the acceptance harness, not in this unit test.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import pytest

from evaluation.hardware.operator_snapshot import (
    BTN_A, BTN_L2, BTN_B, BTN_R1, FLAG_VALID, MAGIC, VERSION, WIRE_FORMAT,
    WIRE_SIZE, OperatorLevels, OperatorSnapshotWriter, pack_record,
)

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "src/controller/include/supervisor/OperatorSnapshot.hh"
REMOTE = REPO / "src/controller/include/core/RemoteState.hh"


def test_wire_size_and_offsets_match_the_header():
    # The header pins these offsets with static_assert; mirror them here so a
    # change on one side cannot silently pass on the other.
    assert struct.calcsize(WIRE_FORMAT) == WIRE_SIZE
    header = HEADER.read_text()
    assert "kOperatorSnapshotVersion = 1u" in header
    assert "0x4f505331u" in header.lower()
    assert VERSION == 1
    assert MAGIC == 0x4F505331
    # Bind each *field name* to its offset, not just "some field at each
    # offset": a same-size swap (lx/ly, session/sequence) keeps every number
    # in place and would silently swap values on the wire.
    expected = {
        "seq": 0, "magic": 8, "version": 12, "flags": 14, "session": 16,
        "sequence": 24, "t": 32, "lx": 40, "ly": 44, "rx": 48, "ry": 52,
        "l2": 56, "r2": 60, "buttons": 64,
    }
    for field, offset in expected.items():
        assert re.search(
            rf"offsetof\(\s*OperatorSnapshotWire,\s*{field}\s*\)\s*==\s*{offset}",
            header), f"header no longer pins {field} at offset {offset}"

    # And the Python packer must put the same value in the same field: packing
    # a distinct marker per field and reading it back through the format's own
    # field order catches a reordering of WIRE_FORMAT itself.
    raw = pack_record(seq=1, session=2, sequence=3, t=4.0, lx=0.5, ly=-0.25,
                      rx=0.125, ry=0.75, l2=0.375, r2=0.625, buttons=BTN_A)
    at = {
        "seq": struct.unpack_from("<Q", raw, 0)[0],
        "magic": struct.unpack_from("<I", raw, 8)[0],
        "version": struct.unpack_from("<H", raw, 12)[0],
        "flags": struct.unpack_from("<H", raw, 14)[0],
        "session": struct.unpack_from("<Q", raw, 16)[0],
        "sequence": struct.unpack_from("<Q", raw, 24)[0],
        "t": struct.unpack_from("<d", raw, 32)[0],
        "lx": struct.unpack_from("<f", raw, 40)[0],
        "ly": struct.unpack_from("<f", raw, 44)[0],
        "rx": struct.unpack_from("<f", raw, 48)[0],
        "ry": struct.unpack_from("<f", raw, 52)[0],
        "l2": struct.unpack_from("<f", raw, 56)[0],
        "r2": struct.unpack_from("<f", raw, 60)[0],
        "buttons": struct.unpack_from("<H", raw, 64)[0],
    }
    assert at["session"] == 2 and at["sequence"] == 3, "session/sequence swapped"
    assert [at["lx"], at["ly"], at["rx"], at["ry"]] == pytest.approx(
        [0.5, -0.25, 0.125, 0.75]), "a stick field is at the wrong offset"
    assert [at["l2"], at["r2"]] == pytest.approx([0.375, 0.625])


def test_pack_roundtrip_fields():
    raw = pack_record(seq=7, session=3, sequence=42, t=1.5, lx=0.1, ly=0.2,
                      rx=-0.3, ry=0.4, l2=0.5, r2=0.6, buttons=BTN_R1 | BTN_A)
    (seq, magic, version, flags, session, sequence, t, lx, ly, rx, ry, l2, r2,
     buttons, r0, r1, r2_) = struct.unpack(WIRE_FORMAT, raw)
    assert (seq, magic, version, flags) == (7, MAGIC, VERSION, FLAG_VALID)
    assert (session, sequence, t) == (3, 42, 1.5)
    assert [lx, ly, rx, ry, l2, r2] == pytest.approx([0.1, 0.2, -0.3, 0.4, 0.5, 0.6])
    assert buttons == BTN_R1 | BTN_A
    assert (r0, r1, r2_) == (0, 0, 0)


def test_invalid_sample_publishes_no_flags():
    levels = OperatorLevels(session=1, sequence=1, t=0.0, levels_valid=False)
    assert levels.flags() == 0


def test_button_bits_match_the_cpp_definitions():
    header = REMOTE.read_text()
    expected = {"kRemoteBtnR1": 0, "kRemoteBtnL2": 5, "kRemoteBtnA": 8,
                "kRemoteBtnB": 9}
    for name, bit in expected.items():
        assert f"{name} = 1u << {bit};" in header
    assert (BTN_R1, BTN_L2, BTN_A, BTN_B) == tuple(1 << b for b in expected.values())


def test_writer_publishes_and_clears(tmp_path):
    if not Path("/dev/shm").is_dir():
        pytest.skip("no /dev/shm")
    writer = OperatorSnapshotWriter("ula_test_writer_snapshot")
    try:
        writer.publish(OperatorLevels(session=2, sequence=9, t=3.25, ly=0.4,
                                      buttons=BTN_R1 | BTN_A))
        raw = Path("/dev/shm/ula_test_writer_snapshot").read_bytes()
        assert len(raw) == WIRE_SIZE
        _, magic, version, flags, session, sequence, t = struct.unpack(
            "<QIHHQQd", raw[:40])
        assert (magic, version, flags, session, sequence) == (
            MAGIC, VERSION, FLAG_VALID, 2, 9)
        assert t == 3.25
        # Even seqlock once the write completed.
        assert struct.unpack("<Q", raw[:8])[0] % 2 == 0
        writer.clear()
        assert struct.unpack("<Q", Path("/dev/shm/ula_test_writer_snapshot")
                             .read_bytes()[:8])[0] % 2 == 0
        assert struct.unpack("<HH", Path("/dev/shm/ula_test_writer_snapshot")
                             .read_bytes()[12:16])[1] == 0
    finally:
        writer.close()
    assert not Path("/dev/shm/ula_test_writer_snapshot").exists()


def test_writer_rejects_bad_names():
    for name in ("", "/abs", "with/slash", "space name", "x" * 201):
        with pytest.raises(ValueError):
            OperatorSnapshotWriter(name)


def test_release_barrier_is_present_and_ordered(monkeypatch):
    """The seqlock's writer side must be sound on the machine it runs on.

    On a TSO machine (x86) plain stores are ordered, so no instruction is
    needed.  On a weakly-ordered machine a real barrier must be found, and if
    it cannot be, the writer must refuse to exist rather than emit records a
    reader could tear.
    """
    import platform
    from evaluation.hardware import operator_snapshot as OS

    assert OS._RELEASE_BARRIER is not None, (
        f"no release barrier on {platform.machine()}: the operator snapshot "
        "cannot be written soundly here")

    # Force the weak-memory path and verify it fails closed when no barrier
    # symbol exists.
    monkeypatch.setattr(OS.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(OS.ctypes, "CDLL", lambda name: (_ for _ in ()).throw(OSError(name)))
    assert OS._load_release_barrier() is None
    monkeypatch.setattr(OS, "_RELEASE_BARRIER", None)
    with pytest.raises(RuntimeError):
        OS.OperatorSnapshotWriter("ula_test_no_barrier")

def test_barrier_fallback_is_never_a_relaxed_fence(monkeypatch):
    """A fence called with __ATOMIC_RELAXED orders nothing.

    The weak-memory fallback must pass __ATOMIC_RELEASE (3) or stronger; a 0
    would look like a barrier and behave like none.
    """
    from evaluation.hardware import operator_snapshot as OS

    calls = []

    class FakeFn:
        restype = None
        argtypes = None

        def __call__(self, order):
            calls.append(order)

    class FakeLib:
        pass

    # setattr, not a class-body assignment: a leading double underscore in a
    # class body would be name-mangled and never found by getattr.
    setattr(FakeLib, "__atomic_thread_fence", FakeFn())  # only this symbol

    monkeypatch.setattr(OS.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(OS.ctypes, "CDLL", lambda name: FakeLib())
    barrier = OS._load_release_barrier()
    assert barrier is not None
    barrier()
    assert calls == [3], f"fence called with {calls}, expected __ATOMIC_RELEASE (3)"
    assert 0 not in calls, "a relaxed fence is not a barrier"
