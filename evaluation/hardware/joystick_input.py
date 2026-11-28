"""Normalized F710 input levels for the Go2 arm/stop state machine (C++).

This module is a decoder and reader/presence layer, deliberately not a safety
state machine. It has no arming, no neutral dwell, no latch and no press/edge
events. C++ owns the single arm/stop state machine, including the neutral
dwell, arm edges and latching; Python exposes only:

* decoded button/stick/trigger levels (:class:`F710State`), including the
  L2+B stop chord as a level;
* independent presence and freshness metadata;
* a source session id, a monotonic sample sequence, and the timestamps those
  decisions were made from (:class:`InputSample`).

The state machine split
-----------------------

* ``present``: the js device/session is open in this source.
* ``reader_alive``: the reader loop called :meth:`JoystickInput.heartbeat`
  (or read an event) recently. This proves **reader health only**. It is not
  evidence that the F710 RF link is alive, that the transmitter is in range,
  or that an operator is holding anything: a frozen F710 behind an open fd
  looks exactly like a healthy reader.
* ``state_fresh``: a level-bearing report arrived recently. This is data
  freshness, not RF evidence either.
* ``valid``: ``present and reader_alive and state_fresh``. It means "these
  levels may be used", never "motion is authorized". Do not feed it into an
  arm decision as clock-based authorization; C++ must require its own
  explicit neutral dwell and arm/stop edges. No Python timeout grants
  motion.

``state`` is neutral whenever ``valid`` is false, so a disconnect, a dead
reader or stale levels can never output motion. That is the only safety
action this layer takes; it does not stop, latch or re-arm anything.

INIT and reconnect
------------------

The reader never synthesizes presses. INIT events are state reports (levels),
not button-press events, and the source exposes no press/edge API at all. A
button held during device open or reconnect therefore appears as a level in a
new session, never as an intentional press:

* :meth:`JoystickInput.connect` starts a new ``session`` with no level report
  (``state_t is None``), so samples are neutral and invalid until a real
  report arrives;
* the first level report in that session establishes a baseline. There is no
  prior level in the session to rise from, and ``session`` changes, so C++
  must treat the first level as a baseline and apply its neutral dwell before
  any arm edge;
* a held button is a level that was already true at the baseline. It cannot
  become a press in this module because this module has no notion of a press.

Linux interface note
--------------------

Events come from ``/dev/input/js*``, the interface
``unitree_mujoco`` reads in
``third-party/unitree_mujoco/simulate/src/physics_joystick.h``. Sticks are
normalized to [-1, 1] with y up, triggers to [0, 1], and buttons use the
``quadruped::kRemoteBtn*`` bit layout of
``src/controller/include/core/RemoteState.hh``. The js API only reports
changes, so an event-only reader cannot attest a held-but-unchanged level;
the e2e feeder should provide periodic level reports (or accept the neutral
fallback when ``state_fresh`` expires). This is deliberate: no production
clock-based authorization is provided.

The F710 layout assumed here is X (XInput) mode as exposed by ``xpad``: axes
0/1 left stick, 2 left trigger, 3/4 right stick, 5 right trigger, 6/7 hat;
buttons 0-3 A/B/X/Y, 4/5 LB/RB, 6/7 Back/Start. DirectInput (D) mode has a
different, unverified map and is out of scope.

Recommended integration point (not done here): let the simulator's
``use_joystick: 1`` / ``joystick_type: "xbox"`` path fill
``LowState.wireless_remote`` from a test-owned virtual js device, or proxy and
rewrite ``wireless_remote`` on the ``rt/lowstate`` topic. Notes for that slice:

* ``MdlUnitreeDriver`` ignores a wireless frame whose 40 bytes are all zero,
  so an emulated neutral frame must still carry a nonzero header.
* The driver and the C++ arm/stop machine latch stop themselves; this module
  intentionally has no latch state to clear.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Iterable, List, Optional

# Linux joystick API event bits (linux/joystick.h).
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
_JS_EVENT_KIND = 0x7F
_JS_EVENT = struct.Struct("<IhBB")  # time_ms, value, type, number

JS_AXIS_MIN = -32768
JS_AXIS_MAX = 32767
_JS_AXIS_SCALE = 32768.0  # mirrors XBoxJoystick::max_value_ = 1 << 15

# Unitree wireless-remote button bits: keep in lockstep with
# src/controller/include/core/RemoteState.hh (kRemoteBtn*).
REMOTE_BTN_R1 = 1 << 0
REMOTE_BTN_L1 = 1 << 1
REMOTE_BTN_START = 1 << 2
REMOTE_BTN_SELECT = 1 << 3
REMOTE_BTN_R2 = 1 << 4
REMOTE_BTN_L2 = 1 << 5
REMOTE_BTN_F1 = 1 << 6
REMOTE_BTN_F2 = 1 << 7
REMOTE_BTN_A = 1 << 8
REMOTE_BTN_B = 1 << 9
REMOTE_BTN_X = 1 << 10
REMOTE_BTN_Y = 1 << 11
REMOTE_BTN_UP = 1 << 12
REMOTE_BTN_RIGHT = 1 << 13
REMOTE_BTN_DOWN = 1 << 14
REMOTE_BTN_LEFT = 1 << 15

# X-mode js button numbers. Guide (8), stick clicks (9, 10) and anything
# above are intentionally unmapped: the Unitree remote has no equivalent.
F710_BUTTON_BITS = {
    0: REMOTE_BTN_A,
    1: REMOTE_BTN_B,
    2: REMOTE_BTN_X,
    3: REMOTE_BTN_Y,
    4: REMOTE_BTN_L1,
    5: REMOTE_BTN_R1,
    6: REMOTE_BTN_SELECT,
    7: REMOTE_BTN_START,
}

F710_AXIS_LEFT_X = 0
F710_AXIS_LEFT_Y = 1
F710_AXIS_LEFT_TRIGGER = 2
F710_AXIS_RIGHT_X = 3
F710_AXIS_RIGHT_Y = 4
F710_AXIS_RIGHT_TRIGGER = 5
F710_AXIS_HAT_X = 6
F710_AXIS_HAT_Y = 7

DEFAULT_DEADZONE = 0.1
DEFAULT_TRIGGER_THRESHOLD = 0.5
# xpad reports the Xbox 360/F710 triggers as ABS_Z/ABS_RZ in [0, 255]
# (Xbox One pads use [0, 1023]; pass that value if such a pad is used).
DEFAULT_TRIGGER_FULL_SCALE = 255.0
# Reader health and level freshness are separate on purpose (see module doc).
DEFAULT_READER_TIMEOUT_S = 0.1
DEFAULT_STATE_TIMEOUT_S = 0.5


# --------------------------------------------------------------- raw events


@dataclass(frozen=True)
class JoystickEvent:
    """One Linux ``js_event``, as read from ``/dev/input/js*``."""

    time_ms: int
    value: int
    type: int
    number: int

    def __post_init__(self) -> None:
        if (self.type & _JS_EVENT_KIND) not in (JS_EVENT_BUTTON,
                                               JS_EVENT_AXIS):
            raise ValueError(f"unknown js event type 0x{self.type:02x}")
        if not 0 <= self.number <= 0xFF:
            raise ValueError(f"js event number out of range: {self.number}")
        if not JS_AXIS_MIN <= self.value <= JS_AXIS_MAX:
            raise ValueError(f"js event value out of range: {self.value}")
        if not 0 <= self.time_ms <= 0xFFFFFFFF:
            raise ValueError(f"js event time out of range: {self.time_ms}")

    @property
    def kind(self) -> int:
        return self.type & _JS_EVENT_KIND

    @property
    def is_init(self) -> bool:
        return bool(self.type & JS_EVENT_INIT)

    @property
    def is_button(self) -> bool:
        return self.kind == JS_EVENT_BUTTON

    @property
    def is_axis(self) -> bool:
        return self.kind == JS_EVENT_AXIS


def unpack_js_event(data: bytes) -> JoystickEvent:
    """Decode one 8-byte ``js_event``; raises ValueError on a short read."""
    if len(data) != _JS_EVENT.size:
        raise ValueError(f"js_event must be {_JS_EVENT.size} bytes, "
                         f"got {len(data)}")
    time_ms, value, event_type, number = _JS_EVENT.unpack(data)
    return JoystickEvent(time_ms, value, event_type, number)


def pack_js_event(event: JoystickEvent) -> bytes:
    """Encode a :class:`JoystickEvent` (for fixtures and replay logs)."""
    return _JS_EVENT.pack(event.time_ms, event.value, event.type,
                          event.number)


# ------------------------------------------------------------- normalization


def normalize_stick(value: int) -> float:
    """Raw signed axis -> [-1, 1]; +32767 maps just below +1."""
    return max(-1.0, min(1.0, value / _JS_AXIS_SCALE))


def normalize_trigger(value: int,
                      full_scale: float = DEFAULT_TRIGGER_FULL_SCALE) -> float:
    """Raw trigger axis -> [0, 1].

    Triggers rest at 0 (or -32768 on some devices) and rise to
    ``full_scale``; everything <= 0 is released. The default full scale is
    xpad's 0..255 for the Xbox 360/F710 layout, not the sticks' 16-bit range.
    """
    if full_scale <= 0.0:
        raise ValueError(f"full_scale must be positive: {full_scale}")
    if value <= 0:
        return 0.0
    return min(1.0, value / full_scale)


def apply_deadzone(value: float, deadzone: float) -> float:
    """Zero a normalized axis inside ``deadzone``, rescaling the remainder.

    Rescaling keeps the usable range [-1, 1]: a value just outside the
    deadzone produces a small command instead of jumping to the deadzone
    magnitude.
    """
    if not 0.0 <= deadzone < 1.0:
        raise ValueError(f"deadzone must be in [0, 1): {deadzone}")
    value = max(-1.0, min(1.0, value))
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    return math.copysign((magnitude - deadzone) / (1.0 - deadzone), value)


@dataclass(frozen=True)
class F710State:
    """Normalized remote levels in the Unitree wireless-remote convention.

    Every field is a level. There are no latches, edges or press flags here;
    C++ decides what a level means over time.
    """

    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    l2: float = 0.0
    r2: float = 0.0
    buttons: int = 0

    @property
    def stop_chord(self) -> bool:
        """Level: True while the Unitree L2+B stop chord is held.

        This is not a latched estop. Python reports the chord exactly as it
        reads it; the C++ arm/stop machine owns latching.
        """
        return (self.buttons & (REMOTE_BTN_L2 | REMOTE_BTN_B)) == \
            (REMOTE_BTN_L2 | REMOTE_BTN_B)

    def is_neutral(self, trigger_threshold: float =
                   DEFAULT_TRIGGER_THRESHOLD) -> bool:
        """Pure level predicate: sticks centered, triggers released, no button.

        Convenience for C++/tests only. It contains no dwell or timing; the
        arm/stop machine owns neutral dwell.
        """
        return (self.buttons == 0
                and abs(self.lx) < 1e-9 and abs(self.ly) < 1e-9
                and abs(self.rx) < 1e-9 and abs(self.ry) < 1e-9
                and self.l2 < trigger_threshold
                and self.r2 < trigger_threshold)


NEUTRAL_STATE = F710State()


# ------------------------------------------------------------------ decoder


class F710Decoder:
    """Incremental, normalized F710 decoder for one js device.

    Unknown axes/buttons are ignored so a device with extra controls still
    works. ``state`` is rebuilt from the raw snapshot on each read; INIT
    events are ordinary state reports (the kernel sends them on open), not
    button presses.
    """

    def __init__(self, *, stick_deadzone: float = DEFAULT_DEADZONE,
                 trigger_full_scale: float =
                 DEFAULT_TRIGGER_FULL_SCALE) -> None:
        if not 0.0 <= stick_deadzone < 1.0:
            raise ValueError(
                f"stick_deadzone must be in [0, 1): {stick_deadzone}")
        if trigger_full_scale <= 0.0:
            raise ValueError(
                f"trigger_full_scale must be positive: {trigger_full_scale}")
        self._stick_deadzone = stick_deadzone
        self._trigger_full_scale = float(trigger_full_scale)
        self.reset()

    def reset(self) -> None:
        # Raw js state; absent axes read as 0, absent buttons as released.
        self._axes = [0] * 8
        self._buttons = [False] * 16

    def apply(self, event: JoystickEvent) -> F710State:
        if event.is_button:
            if event.number < len(self._buttons):
                self._buttons[event.number] = event.value != 0
        else:
            if event.number < len(self._axes):
                self._axes[event.number] = event.value
        return self.state

    @property
    def state(self) -> F710State:
        axes = self._axes
        deadzone = self._stick_deadzone

        def stick(number: int, *, invert: bool = False) -> float:
            value = normalize_stick(axes[number])
            return apply_deadzone(-value if invert else value, deadzone)

        lx = stick(F710_AXIS_LEFT_X)
        ly = stick(F710_AXIS_LEFT_Y, invert=True)
        rx = stick(F710_AXIS_RIGHT_X)
        ry = stick(F710_AXIS_RIGHT_Y, invert=True)
        l2 = normalize_trigger(axes[F710_AXIS_LEFT_TRIGGER],
                               self._trigger_full_scale)
        r2 = normalize_trigger(axes[F710_AXIS_RIGHT_TRIGGER],
                               self._trigger_full_scale)

        buttons = 0
        for number, bit in F710_BUTTON_BITS.items():
            if self._buttons[number]:
                buttons |= bit
        # Match XBoxJoystick exactly: any positive trigger value is pressed.
        # This does not depend on the analog full-scale guess, so the L2+B
        # stop chord works for 0..255 and 0..1023 pads alike.
        if axes[F710_AXIS_LEFT_TRIGGER] > 0:
            buttons |= REMOTE_BTN_L2
        if axes[F710_AXIS_RIGHT_TRIGGER] > 0:
            buttons |= REMOTE_BTN_R2

        # The hat is -1/0/+1 on xpad (some drivers use the full signed range),
        # so direction is the raw sign; normalizing would erase it.
        hat_x = axes[F710_AXIS_HAT_X]
        hat_y = axes[F710_AXIS_HAT_Y]
        if hat_y < 0:
            buttons |= REMOTE_BTN_UP
        elif hat_y > 0:
            buttons |= REMOTE_BTN_DOWN
        if hat_x < 0:
            buttons |= REMOTE_BTN_LEFT
        elif hat_x > 0:
            buttons |= REMOTE_BTN_RIGHT

        return F710State(lx=lx, ly=ly, rx=rx, ry=ry, l2=l2, r2=r2,
                         buttons=buttons)


# -------------------------------------------------------------- input source


@dataclass(frozen=True)
class InputSample:
    """Levels plus independent presence/freshness metadata.

    ``state`` is neutral unless :attr:`valid` is true, so a disconnect, dead
    reader or stale levels cannot output motion. ``valid`` only says the
    levels are usable; it is not an arm/stop decision and must never be used
    as clock-based authorization.

    ``session`` increments at every :meth:`JoystickInput.connect`; ``sequence``
    increments at every sample. C++ can use the session change as the only
    reset signal for its edge detector and the timestamps for its own neutral
    dwell.
    """

    t: float
    sequence: int
    session: int
    session_start_t: Optional[float]
    present: bool
    reader_alive: bool
    state_fresh: bool
    state_t: Optional[float]
    reader_t: Optional[float]
    state: F710State

    @property
    def valid(self) -> bool:
        """Data usability: present, reader healthy, levels fresh.

        Not an authorization to move. The C++ arm/stop machine must still
        require its own neutral dwell and explicit arm/stop levels.
        """
        return self.present and self.reader_alive and self.state_fresh

    @property
    def state_age_s(self) -> Optional[float]:
        """Seconds since the last level report, or None if there was none."""
        if self.state_t is None:
            return None
        return self.t - self.state_t

    @property
    def reader_age_s(self) -> Optional[float]:
        """Seconds since the last reader heartbeat/event, or None."""
        if self.reader_t is None:
            return None
        return self.t - self.reader_t

    @property
    def stop_chord(self) -> bool:
        """Stop-chord level (false while invalid, because state is neutral)."""
        return self.state.stop_chord


class JoystickInput:
    """Clock-injected F710 level source: presence, levels and metadata only.

    Call :meth:`connect` on device open, :meth:`feed` for every js event,
    :meth:`heartbeat` on each reader poll, and :meth:`sample` at the control
    rate. Call :meth:`disconnect` on EOF, read error or ``ENODEV``.

    There is no arm, neutral dwell or latch here. ``heartbeat`` proves only
    that the reader loop is running; it says nothing about F710 RF or operator
    liveness. Do not turn any timeout in this class into motion authority.

    Times are monotonic seconds from any fixed epoch. They must not go
    backwards; replay relies on that to be reproducible.
    """

    def __init__(self, *, stick_deadzone: float = DEFAULT_DEADZONE,
                 trigger_full_scale: float = DEFAULT_TRIGGER_FULL_SCALE,
                 reader_timeout_s: float = DEFAULT_READER_TIMEOUT_S,
                 state_timeout_s: float = DEFAULT_STATE_TIMEOUT_S) -> None:
        if not math.isfinite(reader_timeout_s) or reader_timeout_s <= 0.0:
            raise ValueError(
                f"reader_timeout_s must be positive: {reader_timeout_s}")
        if not math.isfinite(state_timeout_s) or state_timeout_s <= 0.0:
            raise ValueError(
                f"state_timeout_s must be positive: {state_timeout_s}")
        self._decoder = F710Decoder(
            stick_deadzone=stick_deadzone,
            trigger_full_scale=trigger_full_scale)
        self._reader_timeout_s = float(reader_timeout_s)
        self._state_timeout_s = float(state_timeout_s)

        self._present = False
        self._session = 0
        self._session_start_t = None
        self._sequence = 0
        self._reader_t = None    # last heartbeat or event (reader health)
        self._state_t = None     # last level-bearing report
        self._clock = None       # monotonic-time guard

    # -- link lifecycle ---------------------------------------------------

    def connect(self, t: float) -> None:
        """Open a new source session; no level is assumed until reported.

        The session id increments and ``state_t`` stays unset, so samples are
        neutral and invalid until a real event arrives. A held button at
        reconnect is therefore a baseline level, never a press.
        """
        self._check_time(t)
        self._present = True
        self._session += 1
        self._session_start_t = t
        # Opening the device proves presence, not reader health: only a
        # heartbeat (or a read event) sets reader_t.
        self._reader_t = None
        self._state_t = None
        self._decoder.reset()

    def disconnect(self, t: float) -> None:
        """Mark the device gone: presence false, levels cleared to neutral.

        The last session id/start stay visible as metadata; the next
        :meth:`connect` creates a new session.
        """
        self._check_time(t)
        self._present = False
        self._reader_t = None
        self._state_t = None
        self._decoder.reset()

    # -- input ------------------------------------------------------------

    def feed(self, t: float, event: JoystickEvent) -> None:
        """Apply one js event (a level report) and refresh reader health.

        Ignored while disconnected, so a queued press cannot leak across a
        reconnect. INIT events take the same path as any other state report
        and produce only levels.
        """
        self._check_time(t)
        if not self._present:
            return
        self._decoder.apply(event)
        self._reader_t = t
        self._state_t = t

    def heartbeat(self, t: float) -> None:
        """Reader-health heartbeat only; does not refresh level freshness.

        This must not be treated as F710 RF or operator liveness, and it is
        not an authorization. A dead transmitter behind an open device looks
        healthy here.
        """
        self._check_time(t)
        if not self._present:
            return
        self._reader_t = t

    # -- output -----------------------------------------------------------

    def sample(self, t: float) -> InputSample:
        self._check_time(t)
        self._sequence += 1

        present = self._present
        reader_alive = (
            present and self._reader_t is not None
            and t - self._reader_t <= self._reader_timeout_s + 1e-9)
        state_fresh = (
            present and self._state_t is not None
            and t - self._state_t <= self._state_timeout_s + 1e-9)
        # Neutral output unless all three independent conditions hold. This
        # is data usability, not motion authority (see InputSample.valid).
        valid = present and reader_alive and state_fresh
        return InputSample(
            t=t, sequence=self._sequence, session=self._session,
            session_start_t=self._session_start_t, present=present,
            reader_alive=reader_alive, state_fresh=state_fresh,
            state_t=self._state_t, reader_t=self._reader_t,
            state=self._decoder.state if valid else NEUTRAL_STATE)

    # -- internals --------------------------------------------------------

    def _check_time(self, t: float) -> None:
        if not math.isfinite(t):
            raise ValueError(f"time must be finite: {t}")
        if self._clock is not None and t < self._clock:
            raise ValueError(
                f"time moved backwards: {t} after {self._clock}")
        self._clock = t


# ------------------------------------------------------------------- replay


@dataclass(frozen=True)
class TimedEvent:
    """An event stamped in replay time (seconds from the start)."""

    t: float
    event: JoystickEvent


def replay(source: JoystickInput, events: Iterable[TimedEvent], *,
           duration: float, period: float) -> List[InputSample]:
    """Replay recorded events into ``source`` and return periodic samples.

    The source is connected at t=0 (session 1). Events must be ordered,
    inside [0, duration], and are applied at their own timestamps before the
    sample at or after them. Heartbeats are generated at every sample instant
    as a reader loop would; they do not refresh level freshness. The result
    depends only on the arguments (no wall clock), so identical inputs give
    identical samples.
    """
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError(f"duration must be non-negative: {duration}")
    if not math.isfinite(period) or period <= 0.0:
        raise ValueError(f"period must be positive: {period}")

    timeline = list(events)
    previous = -math.inf
    for item in timeline:
        if not math.isfinite(item.t):
            raise ValueError(f"event time must be finite: {item.t}")
        if item.t < previous:
            raise ValueError("events must be ordered by time")
        if not 0.0 <= item.t <= duration:
            raise ValueError(
                f"event at t={item.t} outside [0, {duration}]")
        previous = item.t

    times: List[float] = []
    count = int(duration / period + 1e-12)
    for i in range(count + 1):
        times.append(i * period)
    if times[-1] < duration - 1e-12:
        times.append(duration)

    source.connect(0.0)
    samples: List[InputSample] = []
    index = 0
    for t in times:
        while index < len(timeline) and timeline[index].t <= t + 1e-12:
            source.feed(timeline[index].t, timeline[index].event)
            index += 1
        source.heartbeat(t)
        samples.append(source.sample(t))
    return samples
