"""Read-only observation records for the Go2 simulator path.

Everything in this module is pure: it maps already-exported telemetry into one
normalized frame per sample and applies display filters.  No file, shared
memory, DDS, device or process access happens here.

Two exported record kinds are understood, both written by other components:

* the controller's CSV log (``logs_go2.csv``), whose columns are the
  LogServer variables of the running controller build;
* an optional operator-status JSONL stream, for fields the current CSV build
  does not export (input session/sequence, command owner).  Its absence is
  reported as missing, never guessed.

A field is ``None`` when the source does not export it.  A value is never
synthesized: the GUI must show "not exported" rather than a healthy default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# Observed enumerations (values are the C++ enum values; names are display
# only).  Source: src/controller/include/supervisor/SupervisorStates.hh,
# src/controller/include/control/ControlMessages.hh and
# src/controller/include/supervisor/OperatorModeArbiter.hh.
# --------------------------------------------------------------------------

SUPERVISOR_STATES = {
    0: "PASSIVE",
    1: "STAND_UP",
    2: "BALANCE_STAND",
    3: "LOCOMOTION",
    4: "RL_LOCOMOTION",
}

# ControlMode has a hole at 2: kPassive=0, kStandUp=1, kBalanceStand=3,
# kLocomotion=4, kRlLocomotion=5, kInvalid=100.
CONTROL_MODES = {
    0: "PASSIVE",
    1: "STAND_UP",
    2: "INVALID(2)",
    3: "BALANCE_STAND",
    4: "LOCOMOTION",
    5: "RL_LOCOMOTION",
    100: "INVALID",
}

OPERATOR_MODES = {
    0: "PASSIVE",
    1: "STAND_UP",
    2: "BALANCE_STAND",
    3: "LOCOMOTION",
    4: "RL_LOCOMOTION",
}

OPERATOR_LATCHES = {
    0: "none",
    1: "startup",
    2: "plant_fault",
    3: "plant_expired",
    4: "input_expired",
    5: "input_session",
    6: "input_replay",
    7: "deadman",
    8: "stop",
}

# E-stop reason bits, exactly as src/controller/include/core/EstopLatch.hh
# defines them ("do not renumber").  Names match the header's comments; do not
# add bits the contract does not have -- an unknown bit is reported as
# UNKNOWN(0x..), never guessed, and a bit that exists but is not exercised by
# the loopback harness is still named correctly.
ESTOP_BITS = {
    0x1: "state_timeout",   # kStateStale
    0x2: "operator_stop",   # kRemote: operator stop chord / deadman
    0x4: "loop_overrun",    # kOverrun: loop stall or sustained overrun
    0x8: "fall",            # kFall
}


def _enum_name(table: Dict[int, str], value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    try:
        return table.get(int(value), f"UNKNOWN({int(value)})")
    except (TypeError, ValueError):
        return None


def _finite(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _ints(values: Iterable[float]) -> Tuple[int, ...]:
    return tuple(int(v) for v in values)


# --------------------------------------------------------------------------
# Normalized frame and its parts
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatorInputView:
    present: Optional[bool] = None       # snapshot/transport present
    reader_alive: Optional[bool] = None
    fresh: Optional[bool] = None         # levels usable for motion
    session: Optional[int] = None
    sequence: Optional[int] = None
    sample_age_s: Optional[float] = None
    buttons: Optional[int] = None
    new_frame: Optional[bool] = None
    sticks: Optional[Tuple[float, float, float, float]] = None
    triggers: Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class ArbiterView:
    enabled: Optional[bool] = None
    mode: Optional[str] = None
    latched: Optional[bool] = None
    latch: Optional[str] = None
    owner: Optional[str] = None
    armed: Optional[bool] = None
    input_accepted: Optional[bool] = None
    plant_healthy: Optional[bool] = None
    request_rejected: Optional[bool] = None


@dataclass(frozen=True)
class PlantView:
    healthy: Optional[bool] = None
    driver_fresh: Optional[bool] = None
    estop_flags: Optional[int] = None
    height: Optional[float] = None
    roll: Optional[float] = None
    pitch: Optional[float] = None
    state_age_us: Optional[float] = None
    lowcmd_hz: Optional[float] = None
    max_gap_ms: Optional[float] = None
    overrun_count: Optional[int] = None


@dataclass(frozen=True)
class MotorView:
    tau: Optional[Tuple[float, ...]] = None
    tau_source: Optional[str] = None
    faults: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class Frame:
    """One observed sample, with every absent field left as None."""

    t: float
    supervisor_state: Optional[str] = None
    control_mode: Optional[str] = None
    controller: Optional[str] = None
    operator: OperatorInputView = OperatorInputView()
    arbiter: ArbiterView = ArbiterView()
    plant: PlantView = PlantView()
    motor: MotorView = MotorView()
    command_vel: Optional[Tuple[float, float, float]] = None
    body_vel: Optional[Tuple[float, float, float]] = None
    contacts: Optional[Tuple[float, float, float, float]] = None
    demo: bool = False
    #: Names of field groups this source does not export (display only).
    missing: frozenset = field(default_factory=frozenset)


def estop_bit_names(flags: Optional[int]) -> Tuple[str, ...]:
    """Named latched bits.

    ``None`` means "the record does not export the estop state at all", which
    is not the same as "no fault": callers must render unknown, not healthy.
    Zero means genuinely clear.  Bits outside the contract are reported as
    ``UNKNOWN(0x..)`` rather than silently dropped.
    """
    if flags is None:
        raise ValueError("estop flags not exported")
    if flags == 0:
        return ()
    names = [name for bit, name in sorted(ESTOP_BITS.items()) if flags & bit]
    unknown = flags & ~sum(ESTOP_BITS)
    if unknown:
        names.append(f"UNKNOWN(0x{unknown:x})")
    return tuple(names)


def controller_path(frame: Frame) -> Optional[str]:
    """The gait controller actually running, from the exported mode.

    Derived from the state classes in supervisor/SupervisorStates.hh, which
    say exactly what each state grabs:
      PASSIVE        nothing (damping)
      STAND_UP       MdlStandUp only -- neither MPC nor WBIC
      BALANCE_STAND  WBIC only (useWbc); no MPC
      LOCOMOTION     MPC + WBIC
      RL_LOCOMOTION  the RL line; WBIC only on the residual line, because the
                     joint_pd line drives the legs directly and must not have
                     WBIC overwriting it.
    Presence of policy columns is not evidence of anything.
    """
    return controller_path_for_state(frame.supervisor_state)


# --------------------------------------------------------------------------
# CSV telemetry mapping (controller LogServer export)
# --------------------------------------------------------------------------


class CsvLayout:
    """Column indices for the controller CSV log.

    Parsing is index-based: a 500 Hz log has hundreds of columns and
    DictReader is needlessly slow.  Missing columns stay missing; no
    default value is invented.
    """

    def __init__(self, header: Sequence[str]):
        self.header = list(header)
        self.index = {name.strip(): i for i, name in enumerate(self.header)}

    def has(self, name: str) -> bool:
        return name in self.index

    def get(self, row: Sequence[str], name: str) -> Optional[str]:
        i = self.index.get(name)
        if i is None or i >= len(row):
            return None
        value = row[i]
        return value if value != "" else None

    def num(self, row: Sequence[str], name: str) -> Optional[float]:
        return _finite(self.get(row, name))

    def flag(self, row: Sequence[str], name: str) -> Optional[bool]:
        value = self.num(row, name)
        return None if value is None else bool(int(value))

    def nums(self, row: Sequence[str], name: str, count: int
             ) -> Optional[Tuple[float, ...]]:
        values = [self.num(row, f"{name}[{i}]") for i in range(count)]
        if any(v is None for v in values):
            return None
        return tuple(values)  # type: ignore[return-value]


def _series(layout: CsvLayout, row: Sequence[str], names: Sequence[str]
            ) -> Optional[Tuple[float, ...]]:
    values = [layout.num(row, name) for name in names]
    if any(v is None for v in values):
        return None
    return tuple(values)  # type: ignore[return-value]


def frame_from_csv(layout: CsvLayout, row: Sequence[str]) -> Optional[Frame]:
    """Map one controller CSV row to a frame, or None if it has no time."""
    t = layout.num(row, "time")
    if t is None:
        return None

    missing = set()
    state_value = layout.num(row, "supervisor_state")
    state = _enum_name(SUPERVISOR_STATES, state_value)
    mode = _enum_name(CONTROL_MODES, layout.num(row, "supervisor_control_mode"))

    # --- operator input (only the fields this build logs) -----------------
    op_present = layout.flag(row, "MdlOperatorInput_attached")
    op_valid = layout.flag(row, "MdlOperatorInput_valid")
    op_enabled = layout.flag(row, "MdlOperatorInput_enabled")
    op_new = layout.flag(row, "MdlOperatorInput_new_frame")
    op_age = layout.num(row, "MdlOperatorInput_sample_age_s")
    op_buttons = layout.num(row, "MdlOperatorInput_buttons")
    op_session = layout.num(row, "MdlOperatorInput_session")
    op_sequence = layout.num(row, "MdlOperatorInput_sequence")
    op_sticks = _series(layout, row, [
        "MdlOperatorInput_lx", "MdlOperatorInput_ly",
        "MdlOperatorInput_rx", "MdlOperatorInput_ry"])
    op_triggers = _series(layout, row, [
        "MdlOperatorInput_l2", "MdlOperatorInput_r2"])
    if op_session is None:
        missing.add("input_session")
    if op_sequence is None:
        missing.add("input_sequence")
    if op_sticks is None:
        missing.add("input_levels")

    operator = OperatorInputView(
        present=op_present,
        fresh=op_valid,
        session=None if op_session is None else int(op_session),
        sequence=None if op_sequence is None else int(op_sequence),
        sample_age_s=op_age,
        buttons=None if op_buttons is None else int(op_buttons),
        new_frame=op_new,
        sticks=None if op_sticks is None else tuple(op_sticks),  # type: ignore[arg-type]
        triggers=None if op_triggers is None else tuple(op_triggers),  # type: ignore[arg-type]
    )

    # --- operator arbiter (the supervisor's observed output) --------------
    arb_mode_value = layout.num(row, "supervisor_operator_applied")
    if arb_mode_value is None:
        arb_mode_value = layout.num(row, "supervisor_operator_request")
    arb_latched = layout.flag(row, "supervisor_operator_latched")
    arb_latch = _enum_name(OPERATOR_LATCHES,
                           layout.num(row, "supervisor_operator_latch"))
    arb_owner = layout.get(row, "supervisor_operator_owner")
    arb_armed = layout.flag(row, "supervisor_operator_armed")
    arb_plant = layout.flag(row, "supervisor_operator_plant_healthy")
    arb_rejected = layout.flag(row, "supervisor_operator_request_rejected")
    if arb_owner is None:
        missing.add("arbiter_owner")
    if arb_mode_value is None:
        missing.add("arbiter_mode")

    arbiter = ArbiterView(
        enabled=layout.flag(row, "supervisor_operator_enabled"),
        mode=_enum_name(OPERATOR_MODES, arb_mode_value),
        latched=arb_latched,
        latch=arb_latch,
        owner=arb_owner,
        armed=arb_armed,
        plant_healthy=arb_plant,
        request_rejected=arb_rejected,
    )

    # --- plant / driver ----------------------------------------------------
    estop = layout.num(row, "MdlUnitreeDriver_estop_flags")
    state_age = layout.num(row, "MdlUnitreeDriver_state_age_us")
    lowcmd_hz = layout.num(row, "MdlUnitreeDriver_lowcmd_hz")
    max_gap = layout.num(row, "MdlUnitreeDriver_max_gap_ms")
    overruns = layout.num(row, "MdlUnitreeDriver_overrun_count")
    driver_fresh = None
    if state_age is not None:
        driver_fresh = state_age >= 0.0 and state_age < 20_000.0
    if estop is None:
        missing.add("estop_flags")
    if lowcmd_hz is None:
        missing.add("driver_rate")

    p = layout.nums(row, "MdlStateEstimator_p", 3)
    rpy = layout.nums(row, "MdlStateEstimator_rpy", 3)
    height = None if p is None else p[2]
    if height is None:
        missing.add("height")
    if p is None:
        # A body map is a legitimate fallback only if it is exported.
        body_pos = layout.nums(row, "MdlWBIC_wbc_body_pos", 3)
        if body_pos is not None:
            height = body_pos[2]
            missing.discard("height")

    plant = PlantView(
        healthy=arb_plant,
        driver_fresh=driver_fresh,
        estop_flags=None if estop is None else int(estop),
        height=height,
        roll=None if rpy is None else rpy[0],
        pitch=None if rpy is None else rpy[1],
        state_age_us=state_age,
        lowcmd_hz=lowcmd_hz,
        max_gap_ms=max_gap,
        overrun_count=None if overruns is None else int(overruns),
    )

    # --- motor output and fault -------------------------------------------
    tau = layout.nums(row, "MdlUnitreeDriver_wire_tau", 12)
    tau_source = "wire (driver)"
    if tau is None:
        tau = layout.nums(row, "MdlLegController_tau_cmd", 12)
        tau_source = "command (MdlLegController)"
    if tau is None:
        missing.add("motor_tau")

    motor = MotorView(
        tau=tau,
        tau_source=None if tau is None else tau_source,
        faults=None if estop is None else estop_bit_names(int(estop)),
    )

    # --- command vs measured body velocity --------------------------------
    command = layout.nums(row, "MdlWBIC_wbc_body_vel_cmd", 3)
    if command is None:
        # The RL residual line publishes its commanded velocity separately.
        command = layout.nums(row, "MdlRLPolicy_cmd", 3)
    body = layout.nums(row, "MdlStateEstimator_vBody", 3)
    if body is None:
        body = layout.nums(row, "MdlWBIC_wbc_body_vel", 3)
    if command is None:
        missing.add("command_velocity")
    if body is None:
        missing.add("body_velocity")

    contacts = layout.nums(row, "MdlStateEstimator_contact", 4)
    if contacts is None:
        missing.add("contacts")

    return Frame(
        t=t,
        supervisor_state=state,
        control_mode=mode,
        controller=controller_path_for_state(state),
        operator=operator,
        arbiter=arbiter,
        plant=plant,
        motor=motor,
        command_vel=command,
        body_vel=body,
        contacts=contacts,
        missing=frozenset(missing),
    )


def controller_path_for_state(state: Optional[str]) -> Optional[str]:
    """State -> gait controller, the single mapping both callers share.

    They were duplicated once and disagreed (this copy labelled STAND_UP and
    BALANCE_STAND as "MPC + WBIC").  Keep one implementation.
    """
    if state == "LOCOMOTION":
        return "MPC + WBIC"
    if state == "BALANCE_STAND":
        return "WBIC"
    if state == "STAND_UP":
        return "stand-up"
    if state == "RL_LOCOMOTION":
        return "residual RL + WBC"
    return None


# --------------------------------------------------------------------------
# Optional operator-status JSONL mapping
# --------------------------------------------------------------------------


def _bool(value) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    return None


def _opt_int(value) -> Optional[int]:
    number = _finite(value)
    return None if number is None else int(number)


def _vec(value, count: int) -> Optional[Tuple[float, ...]]:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        return None
    values = tuple(_finite(v) for v in value)
    if any(v is None for v in values):
        return None
    return values  # type: ignore[return-value]


def _nested(obj: dict, name: str) -> dict:
    value = obj.get(name)
    return value if isinstance(value, dict) else {}


def _name_or_enum(value, table: Dict[int, str]) -> Optional[str]:
    if isinstance(value, str):
        return value.strip().upper() if value.strip() else None
    return _enum_name(table, value)


_LATCH_NAMES = frozenset(OPERATOR_LATCHES.values())


def _latch_name(value, table: Dict[int, str]) -> Optional[str]:
    """Latch names are lower-case display strings; accept either form."""
    if isinstance(value, str):
        text = value.strip().lower().replace(" ", "_")
        return text if text in _LATCH_NAMES else text or None
    return _enum_name(table, value)


def frame_from_status(obj: dict, *, demo_default: bool = False
                      ) -> Tuple[Optional[Frame], Optional[str]]:
    """Map one decoded status object.  Returns (frame, error).

    The record contract is documented in OBSERVER.md.  Unknown keys are
    ignored; a record without a finite ``t`` is rejected with an error.
    """
    t = _finite(obj.get("t") if isinstance(obj, dict) else None)
    if t is None:
        return None, "missing or non-finite 't'"

    op = _nested(obj, "operator")
    arb = _nested(obj, "arbiter")
    plant_obj = _nested(obj, "plant")
    motor_obj = _nested(obj, "motor")
    command = _vec(obj.get("command"), 3)
    body = _vec(obj.get("body"), 3)
    contacts = _vec(obj.get("contacts"), 4)

    missing = set()
    if op and op.get("session") is None:
        missing.add("input_session")
    if op and op.get("sequence") is None:
        missing.add("input_sequence")
    if not op:
        missing.update({"input_session", "input_sequence", "input_levels"})
    if not arb:
        missing.add("arbiter")
    if not plant_obj:
        missing.add("plant")
    if motor_obj.get("tau") is not None:
        tau = _vec(motor_obj.get("tau"), 12)
        if tau is None:
            missing.add("motor_tau")
    else:
        tau = None
        missing.add("motor_tau")
    faults = motor_obj.get("faults")
    if faults is not None and not isinstance(faults, (list, tuple)):
        faults = None
    if command is None:
        missing.add("command_velocity")
    if body is None:
        missing.add("body_velocity")
    if contacts is None:
        missing.add("contacts")

    state = _name_or_enum(obj.get("supervisor_state"), SUPERVISOR_STATES)
    mode = _name_or_enum(obj.get("control_mode"), CONTROL_MODES)
    # The observed state is authoritative for the controller family.  An
    # explicit label is used only when no state was exported at all.
    controller = controller_path_for_state(state)
    if controller is None and state is None:
        explicit = obj.get("controller")
        controller = (explicit.strip() if isinstance(explicit, str) and
                      explicit.strip() else None)

    estop = _opt_int(plant_obj.get("estop_flags"))
    operator = OperatorInputView(
        present=_bool(op.get("present")),
        reader_alive=_bool(op.get("reader_alive")),
        fresh=_bool(op.get("fresh")),
        session=_opt_int(op.get("session")),
        sequence=_opt_int(op.get("sequence")),
        sample_age_s=_finite(op.get("sample_age_s")),
        buttons=_opt_int(op.get("buttons")),
        new_frame=_bool(op.get("new_frame")),
        sticks=_vec(op.get("sticks"), 4),
        triggers=_vec(op.get("triggers"), 2),
    )
    arbiter = ArbiterView(
        enabled=_bool(arb.get("enabled")),
        mode=_name_or_enum(arb.get("mode"), OPERATOR_MODES),
        latched=_bool(arb.get("latched")),
        latch=(_latch_name(arb.get("latch"), OPERATOR_LATCHES)
               if arb.get("latch") is not None else None),
        owner=(arb.get("owner").strip()
               if isinstance(arb.get("owner"), str) else None),
        armed=_bool(arb.get("armed")),
        input_accepted=_bool(arb.get("input_accepted")),
        plant_healthy=_bool(arb.get("plant_healthy")),
        request_rejected=_bool(arb.get("request_rejected")),
    )
    plant = PlantView(
        healthy=_bool(plant_obj.get("healthy")),
        driver_fresh=_bool(plant_obj.get("driver_fresh")),
        estop_flags=estop,
        height=_finite(plant_obj.get("height")),
        roll=_finite(plant_obj.get("roll")),
        pitch=_finite(plant_obj.get("pitch")),
        state_age_us=_finite(plant_obj.get("state_age_us")),
        lowcmd_hz=_finite(plant_obj.get("lowcmd_hz")),
        max_gap_ms=_finite(plant_obj.get("max_gap_ms")),
        overrun_count=_opt_int(plant_obj.get("overrun_count")),
    )
    if plant.height is None:
        missing.add("height")
    motor = MotorView(
        tau=tau,
        tau_source=(str(motor_obj.get("tau_source"))
                    if motor_obj.get("tau_source") else None),
        faults=tuple(str(f) for f in faults) if faults else (
            estop_bit_names(estop) if estop is not None else None),
    )
    demo = _bool(obj.get("demo"))
    if demo is None:
        demo = demo_default

    return Frame(
        t=t,
        supervisor_state=state,
        control_mode=mode,
        controller=controller,
        operator=operator,
        arbiter=arbiter,
        plant=plant,
        motor=motor,
        command_vel=command,
        body_vel=body,
        contacts=contacts,
        demo=demo,
        missing=frozenset(missing),
    ), None


# --------------------------------------------------------------------------
# Freshness and history filters (pure)
# --------------------------------------------------------------------------


def freshness(now: float, last_arrival: Optional[float], *,
              stale_after_s: float = 2.0) -> str:
    """LIVE / STALE / NO DATA from the wall-clock arrival of the last frame.

    Freshness is about the file/stream we read, not about robot safety.
    """
    if last_arrival is None:
        return "NO DATA"
    age = now - last_arrival
    if not math.isfinite(age) or age < -1.0:
        return "NO DATA"
    if age <= stale_after_s:
        return "LIVE"
    return "STALE"


@dataclass(frozen=True)
class HistoryFilter:
    modes: Tuple[str, ...] = ()      # empty = every mode
    faults_only: bool = False
    last_s: Optional[float] = None   # window relative to the newest sample

    def apply(self, frames: Sequence[Frame]) -> List[Frame]:
        if not frames:
            return []
        newest = frames[-1].t
        window_start = (newest - self.last_s
                        if self.last_s is not None else -math.inf)
        out: List[Frame] = []
        for frame in frames:
            if frame.t < window_start:
                continue
            if self.modes and frame.supervisor_state not in self.modes:
                continue
            if self.faults_only:
                latched = frame.arbiter.latched is True
                estop = (frame.plant.estop_flags or 0) != 0
                if not (latched or estop):
                    continue
            out.append(frame)
        return out


# --------------------------------------------------------------------------
# Small display helpers
# --------------------------------------------------------------------------


def fnum(value: Optional[float], digits: int = 2, unit: str = "") -> str:
    if value is None or not math.isfinite(value):
        return "-"
    text = f"{value:.{digits}f}"
    return f"{text} {unit}".strip()


def fvec(values: Optional[Sequence[float]], digits: int = 2) -> str:
    if values is None:
        return "-"
    return " ".join(f"{v:.{digits}f}" for v in values)


def flag_text(value: Optional[bool], true="yes", false="no") -> str:
    if value is None:
        return "-"
    return true if value else false


def contact_phase(frame: Frame) -> Optional[Tuple[float, ...]]:
    return frame.contacts


def body_velocity_from_positions(
        positions: Sequence[Sequence[float]], times: Sequence[float]
) -> List[Optional[Tuple[float, float, float]]]:
    """Central-difference velocity for a probe replay (derived, not sensed).

    The loopback probe exports base position but not base velocity; the GUI
    labels this series "derived".  Missing neighbours stay None.
    """
    out: List[Optional[Tuple[float, float, float]]] = []
    n = len(positions)
    for i in range(n):
        lo, hi = max(0, i - 1), min(n - 1, i + 1)
        dt = times[hi] - times[lo]
        if not math.isfinite(dt) or dt <= 0.0:
            out.append(None)
            continue
        out.append(tuple(
            (float(positions[hi][axis]) - float(positions[lo][axis])) / dt
            for axis in range(3)))  # type: ignore[arg-type]
    return out
