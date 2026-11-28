"""Deterministic tests for the standalone F710 levels/metadata slice.

Covers axis normalization and deadzone, the Unitree button-bit contract,
stop-chord levels, independent presence/reader/state validity, source session
and sequence metadata, stale/disconnect neutral output, INIT/reconnect
baselines and pure replay. No device, DDS or simulator is touched, and the
module must not own arming, neutral dwell or latching.
"""

import re
from pathlib import Path

import pytest

from evaluation.hardware import joystick_input as J

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ helpers


def axis(number, value, *, init=False):
    event_type = J.JS_EVENT_AXIS | (J.JS_EVENT_INIT if init else 0)
    return J.JoystickEvent(time_ms=0, value=value, type=event_type,
                           number=number)


def button(number, pressed, *, init=False):
    event_type = J.JS_EVENT_BUTTON | (J.JS_EVENT_INIT if init else 0)
    return J.JoystickEvent(time_ms=0, value=1 if pressed else 0,
                           type=event_type, number=number)


def make_source(**overrides):
    options = dict(stick_deadzone=0.1, reader_timeout_s=0.2,
                   state_timeout_s=0.5)
    options.update(overrides)
    return J.JoystickInput(**options)


def prime(source=None, t=0.0):
    """Connect, report neutral levels and a reader heartbeat at ``t``."""
    if source is None:
        source = make_source()
    source.connect(t)
    source.feed(t, axis(J.F710_AXIS_LEFT_X, 0))
    source.heartbeat(t)
    sample = source.sample(t)
    assert sample.valid and sample.state.is_neutral()
    return source


def timed(t, event):
    return J.TimedEvent(t=t, event=event)


# ----------------------------------------------------------- event decoding


def test_js_event_roundtrip_and_init_bit():
    event = J.JoystickEvent(time_ms=1234, value=-32768,
                            type=J.JS_EVENT_AXIS, number=1)
    assert J.unpack_js_event(J.pack_js_event(event)) == event

    init_axis = axis(1, 100, init=True)
    data = J.pack_js_event(init_axis)
    decoded = J.unpack_js_event(data)
    assert decoded.is_init and decoded.is_axis and not decoded.is_button
    assert decoded.kind == J.JS_EVENT_AXIS

    with pytest.raises(ValueError):
        J.unpack_js_event(data[:-1])

    with pytest.raises(ValueError):
        J.JoystickEvent(time_ms=0, value=0, type=0, number=0)


def test_axis_normalization_and_y_polarity():
    decoder = J.F710Decoder(stick_deadzone=0.0)

    state = decoder.apply(axis(J.F710_AXIS_LEFT_X, 32767))
    assert state.lx == pytest.approx(1.0, abs=1e-4)
    state = decoder.apply(axis(J.F710_AXIS_LEFT_X, -32768))
    assert state.lx == pytest.approx(-1.0)

    # js reports up as negative y; the normalized convention is y up.
    decoder.reset()
    state = decoder.apply(axis(J.F710_AXIS_LEFT_Y, 32767))
    assert state.ly == pytest.approx(-1.0, abs=1e-4)
    state = decoder.apply(axis(J.F710_AXIS_LEFT_Y, -32768))
    assert state.ly == pytest.approx(1.0)

    decoder.reset()
    state = decoder.apply(axis(J.F710_AXIS_RIGHT_X, 16384))
    assert state.rx == pytest.approx(0.5, abs=1e-4)
    state = decoder.apply(axis(J.F710_AXIS_RIGHT_Y, -16384))
    assert state.ry == pytest.approx(0.5, abs=1e-4)


def test_stick_deadzone_and_rescale():
    # 0.1 deadzone: inside is exactly zero, outside is rescaled from the edge.
    decoder = J.F710Decoder(stick_deadzone=0.1)
    assert decoder.apply(axis(J.F710_AXIS_LEFT_X, 3276)).lx == 0.0
    assert decoder.apply(axis(J.F710_AXIS_LEFT_X, -3276)).lx == 0.0

    state = decoder.apply(axis(J.F710_AXIS_LEFT_X, 18022))  # ~0.55 raw
    assert state.lx == pytest.approx(0.5, abs=1e-4)
    state = decoder.apply(axis(J.F710_AXIS_LEFT_X, -18022))
    assert state.lx == pytest.approx(-0.5, abs=1e-4)

    # Full deflection still reaches +-1 after rescaling.
    state = decoder.apply(axis(J.F710_AXIS_LEFT_X, 32767))
    assert state.lx == pytest.approx(1.0, abs=1e-4)
    state = decoder.apply(axis(J.F710_AXIS_LEFT_X, -32768))
    assert state.lx == pytest.approx(-1.0)


def test_trigger_normalization_and_range():
    # xpad: sticks are 16-bit, triggers are 0..255 (Xbox One: 0..1023).
    # Devices that rest at -32768 must also read as released.
    assert J.normalize_trigger(-32768) == 0.0
    assert J.normalize_trigger(0) == 0.0
    assert J.normalize_trigger(128, 255) == pytest.approx(0.502, abs=1e-3)
    assert J.normalize_trigger(255, 255) == 1.0
    assert J.normalize_trigger(16384, 32767) == pytest.approx(0.5, abs=1e-4)
    assert J.normalize_trigger(32767) == 1.0  # clamps a 16-bit trigger

    decoder = J.F710Decoder()
    state = decoder.apply(axis(J.F710_AXIS_LEFT_TRIGGER, 1))
    assert state.l2 > 0.0 and state.buttons & J.REMOTE_BTN_L2
    state = decoder.apply(axis(J.F710_AXIS_LEFT_TRIGGER, 0))
    assert state.l2 == 0.0 and not state.buttons & J.REMOTE_BTN_L2
    state = decoder.apply(axis(J.F710_AXIS_LEFT_TRIGGER, 128))
    assert state.l2 == pytest.approx(0.502, abs=1e-3)

    state = decoder.apply(axis(J.F710_AXIS_RIGHT_TRIGGER, 255))
    assert state.r2 == 1.0 and state.buttons & J.REMOTE_BTN_R2


def test_trigger_button_bit_matches_simulator():
    # XBoxJoystick uses `axis > 0`, independent of analog range; the L2+B
    # chord must not depend on guessing the full scale.
    for value in (1, 128, 255, 1023, 32767):
        decoder = J.F710Decoder()
        state = decoder.apply(axis(J.F710_AXIS_LEFT_TRIGGER, value))
        assert state.buttons & J.REMOTE_BTN_L2, value


def test_buttons_map_to_unitree_bits():
    assert len(set(J.F710_BUTTON_BITS.values())) == len(J.F710_BUTTON_BITS)
    for number, bit in J.F710_BUTTON_BITS.items():
        decoder = J.F710Decoder()
        state = decoder.apply(button(number, True))
        assert state.buttons == bit, number
        assert decoder.apply(button(number, False)).buttons == 0

    # Guide / stick clicks have no Unitree equivalent and must not invent one.
    decoder = J.F710Decoder()
    assert decoder.apply(button(8, True)).buttons == 0
    assert decoder.apply(button(9, True)).buttons == 0


def test_dpad_axes_map_to_direction_bits():
    # xpad hats are -1/0/+1; full-range hats are accepted too.
    cases = [
        (J.F710_AXIS_HAT_Y, -1, J.REMOTE_BTN_UP),
        (J.F710_AXIS_HAT_Y, 1, J.REMOTE_BTN_DOWN),
        (J.F710_AXIS_HAT_X, -1, J.REMOTE_BTN_LEFT),
        (J.F710_AXIS_HAT_X, 1, J.REMOTE_BTN_RIGHT),
        (J.F710_AXIS_HAT_Y, -32768, J.REMOTE_BTN_UP),
        (J.F710_AXIS_HAT_X, 32767, J.REMOTE_BTN_RIGHT),
    ]
    for number, value, bit in cases:
        decoder = J.F710Decoder()
        assert decoder.apply(axis(number, value)).buttons == bit
        assert decoder.apply(axis(number, 0)).buttons == 0


def test_button_bits_match_controller_header():
    """The Python copy must not drift from RemoteState.hh."""
    header = (ROOT / "src" / "controller" / "include" / "core" /
              "RemoteState.hh").read_text()
    pairs = re.findall(r"kRemoteBtn(\w+)\s*=\s*1u\s*<<\s*(\d+)", header)
    assert len(pairs) == 16, header
    for name, shift in pairs:
        python_name = "REMOTE_BTN_" + re.sub(r"(?<!^)(?=[A-Z])", "_",
                                             name).upper()
        assert getattr(J, python_name) == 1 << int(shift), name


# ------------------------------------------------- levels and stop chord


def test_stop_chord_is_a_level_not_a_latch():
    source = prime()
    source.feed(0.05, axis(J.F710_AXIS_LEFT_TRIGGER, 255))
    source.feed(0.05, button(1, True))
    source.heartbeat(0.05)
    sample = source.sample(0.05)
    assert sample.valid and sample.stop_chord
    assert sample.state.buttons & (J.REMOTE_BTN_L2 | J.REMOTE_BTN_B)

    # L2 alone is not the chord; no state persists beyond the levels.
    source.feed(0.1, button(1, False))
    source.heartbeat(0.1)
    assert not source.sample(0.1).stop_chord

    source.feed(0.15, button(1, True))
    source.heartbeat(0.15)
    assert source.sample(0.15).stop_chord

    source.feed(0.2, button(1, False))
    source.feed(0.2, axis(J.F710_AXIS_LEFT_TRIGGER, 0))
    source.heartbeat(0.2)
    assert not source.sample(0.2).stop_chord

    # A later stale sample is neutral, so the held/released level cannot act
    # as a latched stop either.
    source.feed(0.25, axis(J.F710_AXIS_LEFT_TRIGGER, 255))
    source.feed(0.25, button(1, True))
    source.heartbeat(0.25)
    assert source.sample(0.25).stop_chord
    stale = source.sample(0.8)  # reader + state both expired
    assert not stale.valid and not stale.stop_chord
    assert stale.state == J.NEUTRAL_STATE


def test_no_arm_or_latch_api():
    # The C++ side owns one arm/stop machine; this module exposes levels and
    # metadata only (no edge, press, dwell, arm or latch fields/methods).
    fields = set(J.InputSample.__dataclass_fields__)
    assert fields == {
        "t", "sequence", "session", "session_start_t", "present",
        "reader_alive", "state_fresh", "state_t", "reader_t", "state",
    }
    assert set(J.F710State.__dataclass_fields__) == {
        "lx", "ly", "rx", "ry", "l2", "r2", "buttons",
    }
    with pytest.raises(TypeError):
        J.JoystickInput(rearm_neutral_s=0.5)
    forbidden = ("arm", "estop", "latch", "press", "edge", "rearm")
    for name in fields:
        assert not any(word in name for word in forbidden), name

    source = make_source()
    assert not hasattr(source, "armed")
    assert not hasattr(source, "estop_latched")
    assert not hasattr(source, "clear_estop")
    sample = source.sample(0.0)
    assert not hasattr(sample, "armed")
    assert not hasattr(sample, "estop")
    assert not hasattr(sample, "pressed")


# ------------------------------------- presence, reader health, freshness


def test_connect_requires_a_level_report():
    source = make_source()
    source.connect(0.0)
    source.heartbeat(0.0)
    sample = source.sample(0.0)
    assert sample.present and sample.reader_alive
    assert not sample.state_fresh and not sample.valid
    assert sample.state == J.NEUTRAL_STATE
    assert sample.state_t is None
    assert sample.session == 1 and sample.session_start_t == 0.0

    source.feed(0.1, axis(J.F710_AXIS_LEFT_X, 0))
    source.heartbeat(0.1)
    sample = source.sample(0.1)
    assert sample.valid and sample.state_fresh
    assert sample.state_t == 0.1


def test_heartbeat_only_proves_reader_health():
    source = make_source(reader_timeout_s=0.2, state_timeout_s=0.3)
    prime(source)
    # Reader keeps beating, but levels have not been reported since t=0.
    for t in (0.1, 0.2, 0.3, 0.4):
        source.heartbeat(t)
    sample = source.sample(0.4)
    assert sample.present and sample.reader_alive
    assert not sample.state_fresh and not sample.valid
    assert sample.state == J.NEUTRAL_STATE
    assert sample.state_age_s == pytest.approx(0.4)
    assert sample.reader_age_s == 0.0


def test_reader_timeout_is_independent_of_state_freshness():
    source = make_source(reader_timeout_s=0.1, state_timeout_s=1.0)
    prime(source)

    sample = source.sample(0.2)  # no heartbeat for 0.2 s
    assert sample.present
    assert not sample.reader_alive
    assert sample.state_fresh
    assert not sample.valid and sample.state == J.NEUTRAL_STATE

    source.heartbeat(0.2)
    sample = source.sample(0.2)
    assert sample.reader_alive and sample.state_fresh and sample.valid


def test_disconnect_never_outputs_motion():
    source = prime()
    source.feed(0.05, axis(J.F710_AXIS_LEFT_X, 30000))
    source.heartbeat(0.05)
    before = source.sample(0.05)
    assert before.valid and before.state.lx > 0.8

    source.disconnect(0.1)
    gone = source.sample(0.1)
    assert not gone.present and not gone.reader_alive
    assert not gone.state_fresh and not gone.valid
    assert gone.state == J.NEUTRAL_STATE
    assert gone.state_t is None
    # The last session id/start remain visible, but no levels survive.
    assert gone.session == 1 and gone.session_start_t == 0.0

    # Events while disconnected are ignored, not queued.
    source.feed(0.12, axis(J.F710_AXIS_LEFT_X, 30000))
    ignored = source.sample(0.12)
    assert ignored.state == J.NEUTRAL_STATE and not ignored.valid


# ------------------------------------------------ INIT and reconnect rules


def test_init_event_is_a_level_not_a_press():
    source = prime()
    source.feed(0.1, button(0, True, init=True))
    source.heartbeat(0.1)
    sample = source.sample(0.1)
    assert sample.valid and sample.state.buttons & J.REMOTE_BTN_A

    # The same level from a normal event produces the same levels: there is
    # no press/edge distinction anywhere in this API.
    other = prime()
    other.feed(0.1, button(0, True))
    other.heartbeat(0.1)
    assert other.sample(0.1).state == sample.state


def test_reconnect_baselines_held_button_in_new_session():
    source = prime()
    source.feed(0.05, button(0, True))
    source.heartbeat(0.05)
    first = source.sample(0.05)
    assert first.valid and first.session == 1
    assert first.state.buttons & J.REMOTE_BTN_A
    sequence = [first.sequence]

    source.disconnect(0.1)
    sequence.append(source.sample(0.1).sequence)

    # New session: no level is assumed until a report arrives.
    source.connect(0.2)
    source.heartbeat(0.2)
    pending = source.sample(0.2)
    sequence.append(pending.sequence)
    assert pending.session == 2 and pending.session_start_t == 0.2
    assert pending.present and pending.reader_alive
    assert not pending.state_fresh and not pending.valid
    assert pending.state == J.NEUTRAL_STATE

    # The INIT report after reconnect exposes the still-held button as a
    # baseline level of the new session. There is no prior level in this
    # session to rise from, and no press flag to mistake it for an edge.
    source.feed(0.3, button(0, True, init=True))
    source.heartbeat(0.3)
    held = source.sample(0.3)
    sequence.append(held.sequence)
    assert held.session == 2 and held.session_start_t == 0.2
    assert held.valid and held.state.buttons & J.REMOTE_BTN_A
    assert held.state_t == 0.3 and held.state_age_s == 0.0
    assert not hasattr(held, "pressed") and not hasattr(held, "edge")

    assert sequence == sorted(sequence)
    assert len(set(sequence)) == len(sequence)


def test_session_and_sequence_metadata_are_monotonic():
    source = make_source()
    sample = source.sample(0.0)
    assert sample.sequence == 1 and sample.session == 0
    assert sample.session_start_t is None

    source.connect(0.1)
    second = source.sample(0.1)
    assert second.sequence == 2 and second.session == 1
    assert second.session_start_t == 0.1

    # Re-opening while present is a new session too (reader restart).
    source.connect(0.2)
    third = source.sample(0.2)
    assert third.sequence == 3 and third.session == 2
    assert third.session_start_t == 0.2

    source.disconnect(0.3)
    fourth = source.sample(0.3)
    assert fourth.sequence == 4 and fourth.session == 2
    source.connect(0.4)
    fifth = source.sample(0.4)
    assert fifth.sequence == 5 and fifth.session == 3

    times = [s.t for s in (sample, second, third, fourth, fifth)]
    assert times == sorted(times)


def test_monotonic_time_is_enforced():
    source = make_source()
    source.connect(1.0)
    with pytest.raises(ValueError):
        source.feed(0.9, axis(0, 0))
    with pytest.raises(ValueError):
        source.sample(float("nan"))


# ------------------------------------------------------------------- replay


def test_replay_is_deterministic_and_exposes_levels_only():
    events = [
        timed(0.0, axis(J.F710_AXIS_LEFT_X, 0)),
        timed(0.6, axis(J.F710_AXIS_LEFT_X, 20000)),
        timed(0.9, axis(J.F710_AXIS_LEFT_X, 0)),
        timed(1.0, button(0, True)),
        timed(1.1, button(0, False)),
    ]
    first = J.replay(make_source(), events, duration=1.4, period=0.02)
    second = J.replay(make_source(), events, duration=1.4, period=0.02)
    assert first == second

    def at(t):
        return next(s for s in first if abs(s.t - t) < 1e-9)

    assert at(0.0).valid and at(0.0).state.is_neutral()
    # Heartbeats continue, but levels are stale between reports.
    assert not at(0.56).valid and at(0.56).state == J.NEUTRAL_STATE
    assert at(0.7).valid and at(0.7).state.lx > 0.4
    assert at(0.92).valid and at(0.92).state.is_neutral()
    assert at(1.02).valid and at(1.02).state.buttons & J.REMOTE_BTN_A
    assert at(1.12).valid and at(1.12).state.buttons == 0

    sequences = [s.sequence for s in first]
    assert sequences == list(range(1, len(first) + 1))
    assert all(s.session == 1 for s in first)


def test_replay_stop_chord_is_level_only():
    events = [
        timed(0.0, axis(J.F710_AXIS_LEFT_X, 0)),
        timed(0.6, axis(J.F710_AXIS_LEFT_TRIGGER, 255)),
        timed(0.6, button(1, True)),
        timed(0.7, button(1, False)),
        timed(0.8, axis(J.F710_AXIS_LEFT_TRIGGER, 0)),
    ]
    samples = J.replay(make_source(), events, duration=1.4, period=0.02)

    def at(t):
        return next(s for s in samples if abs(s.t - t) < 1e-9)

    assert not at(0.58).stop_chord
    assert at(0.62).valid and at(0.62).stop_chord
    assert at(0.72).valid and not at(0.72).stop_chord  # B released
    assert at(0.82).valid and not at(0.82).stop_chord  # L2 released
    # No latch survives the release, and a stale sample is neutral.
    assert not at(1.4).valid and not at(1.4).stop_chord


def test_replay_rejects_bad_timelines():
    events = [timed(0.2, axis(0, 0)), timed(0.1, axis(0, 0))]
    with pytest.raises(ValueError):
        J.replay(make_source(), events, duration=1.0, period=0.02)
    with pytest.raises(ValueError):
        J.replay(make_source(), [timed(1.1, axis(0, 0))],
                 duration=1.0, period=0.02)
