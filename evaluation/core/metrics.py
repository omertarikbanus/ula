#!/usr/bin/env python3
"""
metrics.py — Survival + continuous metrics from a run's timeseries log.

Ported verbatim from comparison/eval_wbic.py:63-167 and eval_rl.py:105-186 so
results are directly comparable to prior validated runs. Both controllers are
scored over the SAME window [onset, onset + T_EVAL] with the SAME z-band, so
survival is defined identically.

The log is data/current/logs.csv (host, WBIC) or /app/data/current/
logs.csv (container, RL). Column names below match what the sim logger emits.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List

# --- Survival / window constants (must stay identical across controllers) ---
ONSET_COLUMN = "MdlSimDriver_external_force_onset_time"
ONSET_PHASE_COLUMN = "MdlSimDriver_external_force_onset_phase"
# Legacy height band, used only for logs made before simulator-truth telemetry.
Z_MIN, Z_MAX = 0.20, 0.75
COMMON_FALL_VERSION = "common_fall_v1"
MAX_ABS_ROLL_RAD = 0.8
MAX_ABS_PITCH_RAD = 1.0
BASE_CONTACT_FORCE_N = 1.0
VX_DESIRED = 0.8               # m/s — commanded forward speed
T_EVAL = 5.5                   # s — common post-onset scoring window
WINDOW_TOL = 0.05              # s — one control step of slack
T_RESPONSE = 1.0               # s — transient window after onset for peak response

# Journal metrics use the active models/go2/robot.xml inertial masses:
# 6.921 kg body + 4 * (0.678 + 1.152 + 0.194) kg legs = 15.017 kg.
# These values are analysis constants, not controller or training parameters.
ROBOT_MASS_KG = 15.017
GRAVITY_M_S2 = 9.81
# Unitree Go2 per-joint limits, [abad, hip, knee], matching
# config/default/control_params.toml. The log lays joints out as
# [abad, hip, knee] x 4 legs, stride 3.
TORQUE_LIMIT_NM = [23.7, 23.7, 45.43]
MIN_COT_DISTANCE_M = 0.10
POSITION_SETTLE_TOL_M = (0.05, 0.05, 0.03)
ORIENTATION_SETTLE_TOL_RAD = math.radians(5.0)
RECOVERY_VELOCITY_TOL_M_S = 0.15
RECOVERY_HOLD_S = 0.50

# Log column names.
# Two time axes exist in the log: a wall-clock "time" column (the LogServer stamps
# rows on its own thread) and "MdlSimDriver_sim_time" (MuJoCo d->time). onset_time
# is in SIM time, so the metric MUST window against the sim-time axis or it lands
# ~1 s off the real push (with realtime=false the two clocks drift). Prefer sim
# time; fall back to wall-clock only for logs recorded before the sim-time fix.
SIM_TIME_COL = "MdlSimDriver_sim_time"
WALL_TIME_COL = "time"
COL_TIME = SIM_TIME_COL
COL_Z = "MdlStateEstimator_p[2]"
COL_ROLL = "MdlStateEstimator_rpy[0]"
COL_PITCH = "MdlStateEstimator_rpy[1]"
COL_YAW = "MdlStateEstimator_rpy[2]"
COL_VX = "MdlStateEstimator_vWorld[0]"
COL_CONTACT = "MdlStateEstimator_contact[{}]"
COL_FOOTCMD = "MdlWBIC_wbc_foot_pos_cmd[{}]"       # commanded foot pos (swing target)
COL_ACTION = "RLPipelineRuntime_rl_dbg_action[{}]"  # RL policy action (RL log only)
COL_POS = "MdlStateEstimator_p[{}]"
COL_RPY = "MdlStateEstimator_rpy[{}]"
COL_POS_CMD = "MdlConvexMPC_mpc_body_pos_cmd[{}]"
COL_RPY_CMD = "MdlConvexMPC_mpc_body_rpy_cmd[{}]"
# RL never runs MdlConvexMPC, but MdlRLLocomotionState computes and sends WBIC
# the same kind of commanded body pose (integrated from the policy's velocity
# command); these columns are its logged equivalent.
COL_POS_CMD_RL = "MdlRLLocomotionState_rl_body_pos_cmd[{}]"
COL_RPY_CMD_RL = "MdlRLLocomotionState_rl_body_rpy_cmd[{}]"
COL_CMD_VEL_PD = "MdlRLJointPD_cmd_vel[{}]"
COL_JOINT_TAU = "MdlSimDriver_joint_tau_mapped[{}]"
# Mechanical effort must use simulator truth, not the noisy controller-facing
# joint velocity. The raw actuator channel is evaluator telemetry.
COL_JOINT_VEL = "MdlSimDriver_joint_vel_raw_act[{}]"
COL_TRUTH_POS = "MdlSimDriver_truth_base_pos[{}]"
COL_TRUTH_RPY = "MdlSimDriver_truth_base_rpy[{}]"
COL_TRUTH_VEL = "MdlSimDriver_truth_base_vel_world[{}]"
COL_TRUTH_BASE_CONTACT = "MdlSimDriver_truth_base_contact_force_norm"

# Runtime leg order is FR, FL, HR, HL.
# Leg name -> the 3 xyz indices into the 12-wide foot vectors.
LEG_SLICES = {"fr": (0, 1, 2), "fl": (3, 4, 5), "rr": (6, 7, 8), "rl": (9, 10, 11)}
# Leg name -> the 2 footstep-residual action indices (x, y). From
# MdlRLCommandSource.cc: residual_base = 15 + leg*2, legs FR,FL,HR,HL = 0..3.
LEG_ACTION_FOOTSTEP = {"fr": (15, 16), "fl": (17, 18), "rr": (19, 20), "rl": (21, 22)}

# Survival + continuous metrics (both controllers).
SURVIVAL_KEYS = [
    "survived", "survival_time", "onset_time", "failure_criterion",
    "failure_reason", "completed_horizon", "mean_z", "std_z",
    "mean_roll", "mean_pitch", "mean_vx", "vx_rmse",
    "recovered", "recovery_time_s", "terminal_velocity_error_m_s",
    "terminal_orientation_error_rad",
    "contact_duty_fl", "contact_duty_fr", "contact_duty_rl", "contact_duty_rr",
]
# Transient response to the impulse, in [onset, onset+T_RESPONSE] (both
# controllers — rpy and foot_pos_cmd are logged for B and RL alike). Peaks are
# SIGNED deviations from the value at onset; t_* are seconds after onset.
TRANSIENT_KEYS = [
    "peak_roll", "peak_pitch", "peak_yaw",
    "t_peak_roll", "t_peak_pitch", "t_peak_yaw",
    "resid_rpy_end",
    "peak_footcmd_disp_fl", "peak_footcmd_disp_fr",
    "peak_footcmd_disp_rl", "peak_footcmd_disp_rr",
]
TRACKING_KEYS = [
    "tracking_pos_rmse_x_m", "tracking_pos_rmse_y_m", "tracking_pos_rmse_z_m",
    "tracking_rpy_rmse_roll_rad", "tracking_rpy_rmse_pitch_rad",
    "tracking_rpy_rmse_yaw_rad",
    "tracking_pos_iae_x_m_s", "tracking_pos_iae_y_m_s",
    "tracking_pos_iae_z_m_s", "tracking_rpy_iae_roll_rad_s",
    "tracking_rpy_iae_pitch_rad_s", "tracking_rpy_iae_yaw_rad_s",
    "tracking_peak_pos_error_m", "tracking_peak_rpy_error_rad",
    "tracking_end_pos_error_m", "tracking_end_rpy_error_rad",
    "tracking_settling_time_s",
]
EFFORT_KEYS = [
    "metric_window_duration_s", "horizontal_displacement_m",
    "torque_rms_Nm", "torque_p95_abs_Nm", "torque_peak_abs_Nm",
    "torque_saturation_fraction", "torque_rate_rms_Nm_s",
    "torque_rms_abad_Nm", "torque_rms_hip_Nm", "torque_rms_knee_Nm",
    "torque_peak_abad_Nm", "torque_peak_hip_Nm", "torque_peak_knee_Nm",
    "mech_power_abs_mean_W", "mech_power_positive_mean_W",
    "mech_energy_abs_J", "mech_energy_positive_J",
    "mechanical_cot_abs", "mechanical_cot_positive",
]
# Fields whose absence means a future journal evaluation is not instrumented
# correctly. Settling time may legitimately be NaN (never settled), and CoT may
# be NaN after negligible displacement, so neither belongs here.
JOURNAL_REQUIRED_FINITE_KEYS = [
    key for key in TRACKING_KEYS if key != "tracking_settling_time_s"
] + [
    key for key in EFFORT_KEYS
    if key not in ("mechanical_cot_abs", "mechanical_cot_positive")
]
# RL-only: peak policy action reaction in the response window (raw normalized
# action). Computed by action_metrics(), appended to the RL summary only.
RL_ACTION_KEYS = [
    "peak_action_footstep_fl", "peak_action_footstep_fr",
    "peak_action_footstep_rl", "peak_action_footstep_rr",
    "peak_action_vres_xy", "peak_action_vres_yaw",
]

# Shared summary schema. WBIC uses index col "run"; RL uses "episode" and adds
# ep_reward/ep_steps + RL_ACTION_KEYS — handled by the callers.
METRIC_KEYS = SURVIVAL_KEYS + TRANSIENT_KEYS + TRACKING_KEYS + EFFORT_KEYS


def empty_metrics() -> Dict[str, float]:
    m = {k: float("nan") for k in METRIC_KEYS}
    m["survived"] = 0
    m["survival_time"] = 0.0
    m["failure_criterion"] = COMMON_FALL_VERSION
    m["failure_reason"] = "missing_or_empty_log"
    m["completed_horizon"] = 0
    m["recovered"] = 0
    return m


def nonfinite_required_journal_metrics(
        metrics: Dict[str, float], require_tracking: bool = True) -> List[str]:
    """Required journal fields that are absent, non-numeric, or non-finite.

    ``require_tracking=False`` drops the TRACKING_KEYS half of the check: RL
    episodes never run MdlConvexMPC, so `_tracking()` is all-NaN by
    construction (no command channel to diff against), not a missed-telemetry
    bug. WBIC always runs it and should keep the full check.
    """
    keys = JOURNAL_REQUIRED_FINITE_KEYS if require_tracking else [
        key for key in JOURNAL_REQUIRED_FINITE_KEYS if key not in TRACKING_KEYS
    ]
    bad = []
    for key in keys:
        try:
            finite = math.isfinite(float(metrics[key]))
        except (KeyError, TypeError, ValueError):
            finite = False
        if not finite:
            bad.append(key)
    return bad


def _load_rows(path: Path) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_rows(path: Path) -> List[dict]:
    """Public loader: read a logs.csv into a list of row dicts (empty if absent)."""
    if not Path(path).exists():
        return []
    return _load_rows(Path(path))


def time_col(rows: List[dict]) -> str:
    """The time axis to window against: sim time if present, else wall-clock.

    onset_time is in sim time, so sim time is required for correct alignment; the
    wall-clock fallback only keeps old (pre-fix) logs from crashing.
    """
    return SIM_TIME_COL if (rows and SIM_TIME_COL in rows[0]) else WALL_TIME_COL


def compute_metrics(rows: List[dict],
                    vx_desired: float = VX_DESIRED) -> Dict[str, float]:
    """Compute scalar metrics from a run's timeseries rows (list of dicts).

    This is the single source of truth for survival, shared by WBIC and RL. RL
    callers pass rows from their DataFrame; the early-termination override
    (ep_steps < horizon => fall) is applied by the RL runner, not here.
    `vx_desired` is the forward speed the run was commanded at.
    """
    if not rows:
        return empty_metrics()

    tcol = time_col(rows)
    # The column is 0 until the gait-phase crossing latches the onset, then
    # holds the realised value, so the latched onset is the column's maximum.
    onset_time = (max(float(r[ONSET_COLUMN]) for r in rows)
                  if ONSET_COLUMN in rows[0] else 0.0)

    window_end = onset_time + T_EVAL
    window = [r for r in rows
              if onset_time <= float(r[tcol]) <= window_end]
    if not window:
        # Robot fell before onset — immediate failure, not missing data.
        m = empty_metrics()
        m["onset_time"] = onset_time
        return m

    has_truth = all(name in rows[0] for name in (
        COL_TRUTH_POS.format(2), COL_TRUTH_RPY.format(0),
        COL_TRUTH_RPY.format(1), COL_TRUTH_BASE_CONTACT))
    z_col = COL_TRUTH_POS.format(2) if has_truth else COL_Z
    roll_col = COL_TRUTH_RPY.format(0) if has_truth else COL_ROLL
    pitch_col = COL_TRUTH_RPY.format(1) if has_truth else COL_PITCH
    vx_col = (COL_TRUTH_VEL.format(0)
              if has_truth and COL_TRUTH_VEL.format(0) in rows[0] else COL_VX)

    z_vals = [float(r[z_col]) for r in window]
    survived = 1
    failure_reason = "none"

    last_time = float(window[-1][tcol])
    survival_time = last_time - onset_time
    for r in window:
        values = [float(r[z_col]), float(r[roll_col]), float(r[pitch_col])]
        if not all(math.isfinite(value) for value in values):
            survival_time = float(r[tcol]) - onset_time
            survived = 0
            failure_reason = "nonfinite_state"
            break
        if has_truth and not math.isfinite(float(r[COL_TRUTH_BASE_CONTACT])):
            survival_time = float(r[tcol]) - onset_time
            survived = 0
            failure_reason = "nonfinite_contact"
            break
        if has_truth and float(r[COL_TRUTH_BASE_CONTACT]) > BASE_CONTACT_FORCE_N:
            survival_time = float(r[tcol]) - onset_time
            survived = 0
            failure_reason = "base_contact"
            break
        if has_truth and (abs(float(r[roll_col])) > MAX_ABS_ROLL_RAD or
                          abs(float(r[pitch_col])) > MAX_ABS_PITCH_RAD):
            survival_time = float(r[tcol]) - onset_time
            survived = 0
            failure_reason = "attitude"
            break
        if not has_truth and not (Z_MIN <= float(r[z_col]) <= Z_MAX):
            survival_time = float(r[tcol]) - onset_time
            survived = 0
            failure_reason = "legacy_height_band"
            break

    # Full-horizon requirement: a truncated/early-terminated log can't survive.
    if survived and last_time < onset_time + T_EVAL - WINDOW_TOL:
        survived = 0
        failure_reason = "incomplete_horizon"
    completed_horizon = int(last_time >= onset_time + T_EVAL - WINDOW_TOL)

    mean_z = sum(z_vals) / len(z_vals)
    std_z = math.sqrt(sum((z - mean_z) ** 2 for z in z_vals) / len(z_vals))

    roll_vals = [abs(float(r[roll_col])) for r in window]
    pitch_vals = [abs(float(r[pitch_col])) for r in window]
    mean_roll = sum(roll_vals) / len(roll_vals)
    mean_pitch = sum(pitch_vals) / len(pitch_vals)

    vx_vals = [float(r[vx_col]) for r in window]
    mean_vx = sum(vx_vals) / len(vx_vals)
    vx_rmse = math.sqrt(sum((v - vx_desired) ** 2 for v in vx_vals) / len(vx_vals))

    def duty(idx: int) -> float:
        vals = [float(r[COL_CONTACT.format(idx)]) for r in window]
        return sum(1 for v in vals if v > 0.5) / len(vals)

    m = {
        "survived": survived,
        "survival_time": round(survival_time, 4),
        "onset_time": round(onset_time, 4),
        "failure_criterion": (COMMON_FALL_VERSION if has_truth
                              else "legacy_height_band_v0"),
        "failure_reason": failure_reason,
        "completed_horizon": completed_horizon,
        "mean_z": round(mean_z, 6),
        "std_z": round(std_z, 6),
        "mean_roll": round(mean_roll, 6),
        "mean_pitch": round(mean_pitch, 6),
        "mean_vx": round(mean_vx, 6),
        "vx_rmse": round(vx_rmse, 6),
        "contact_duty_fl": round(duty(1), 4),
        "contact_duty_fr": round(duty(0), 4),
        "contact_duty_rl": round(duty(3), 4),
        "contact_duty_rr": round(duty(2), 4),
    }
    m.update(_recovery(window, tcol, onset_time, survived, roll_col,
                       pitch_col, vx_col, vx_desired))
    m.update(_transient(rows, onset_time, window))
    m.update(_tracking(window, tcol, onset_time))
    m.update(_effort(window, tcol))
    return m


def _recovery(window, tcol, onset_time, survived, roll_col, pitch_col, vx_col,
              vx_desired):
    """Secondary recovery outcome against the external velocity command.

    Recovery requires velocity and level-body errors to remain within their
    tolerances for a continuous 0.5 s. The learned controller's internal
    residual command is intentionally not the reference being graded.
    """
    vy_col = (COL_TRUTH_VEL.format(1)
              if COL_TRUTH_VEL.format(1) in window[0] else
              "MdlStateEstimator_vWorld[1]")

    def desired(row):
        if COL_CMD_VEL_PD.format(0) in row:
            return (float(row[COL_CMD_VEL_PD.format(0)]),
                    float(row[COL_CMD_VEL_PD.format(1)]))
        return vx_desired, 0.0

    def errors(row):
        vx_des, vy_des = desired(row)
        velocity = math.hypot(float(row[vx_col]) - vx_des,
                              float(row.get(vy_col, 0.0)) - vy_des)
        orientation = math.hypot(float(row[roll_col]), float(row[pitch_col]))
        return velocity, orientation

    terminal_velocity, terminal_orientation = errors(window[-1])
    recovery_time = float("nan")
    if survived:
        start = None
        for row in window:
            velocity, orientation = errors(row)
            good = (velocity <= RECOVERY_VELOCITY_TOL_M_S and
                    orientation <= ORIENTATION_SETTLE_TOL_RAD)
            now = float(row[tcol])
            start = now if good and start is None else start
            if not good:
                start = None
            elif now - start >= RECOVERY_HOLD_S:
                recovery_time = start - onset_time
                break
    return {
        "recovered": int(math.isfinite(recovery_time)),
        "recovery_time_s": (round(recovery_time, 6)
                            if math.isfinite(recovery_time) else recovery_time),
        "terminal_velocity_error_m_s": round(terminal_velocity, 6),
        "terminal_orientation_error_rad": round(terminal_orientation, 6),
    }


def _angle_error(actual: float, desired: float) -> float:
    """Shortest signed angular error in radians."""
    return math.atan2(math.sin(actual - desired), math.cos(actual - desired))


def _trapz(samples, value_fn) -> float:
    """Trapezoidal time integral over ``[(time, value), ...]`` records."""
    total = 0.0
    for left, right in zip(samples, samples[1:]):
        dt = right[0] - left[0]
        if dt > 0.0:
            total += 0.5 * (value_fn(left) + value_fn(right)) * dt
    return total


def _tracking(window: List[dict], tcol: str, onset: float) -> Dict[str, float]:
    """Command-relative body position/orientation errors over the score window."""
    out = {key: float("nan") for key in TRACKING_KEYS}
    if not window:
        return out
    # WBIC logs MdlConvexMPC's command; RL never runs MdlConvexMPC but logs
    # the equivalent command MdlRLLocomotionState sends WBIC instead. Pick
    # whichever is actually present rather than assuming WBIC.
    if _col(window[0], COL_POS_CMD.format(0)) is not None:
        pos_cmd_col, rpy_cmd_col = COL_POS_CMD, COL_RPY_CMD
    elif _col(window[0], COL_POS_CMD_RL.format(0)) is not None:
        pos_cmd_col, rpy_cmd_col = COL_POS_CMD_RL, COL_RPY_CMD_RL
    elif _col(window[0], COL_CMD_VEL_PD.format(0)) is not None:
        return _tracking_joint_pd(window, tcol, onset)
    else:
        return out
    samples = []
    for row in window:
        t = _col(row, tcol)
        actual_pos = [_col(row, COL_POS.format(i)) for i in range(3)]
        desired_pos = [_col(row, pos_cmd_col.format(i)) for i in range(3)]
        actual_rpy = [_col(row, COL_RPY.format(i)) for i in range(3)]
        desired_rpy = [_col(row, rpy_cmd_col.format(i)) for i in range(3)]
        values = [t, *actual_pos, *desired_pos, *actual_rpy, *desired_rpy]
        if any(value is None or not math.isfinite(value) for value in values):
            continue
        pos_error = tuple(a - d for a, d in zip(actual_pos, desired_pos))
        rpy_error = tuple(_angle_error(a, d)
                          for a, d in zip(actual_rpy, desired_rpy))
        samples.append((t, pos_error, rpy_error))
    if len(samples) < 2:
        return out

    duration = samples[-1][0] - samples[0][0]
    if duration <= 0.0:
        return out

    pos_names = ("x", "y", "z")
    rpy_names = ("roll", "pitch", "yaw")
    for i, name in enumerate(pos_names):
        squared = _trapz(samples, lambda sample, j=i: sample[1][j] ** 2)
        absolute = _trapz(samples, lambda sample, j=i: abs(sample[1][j]))
        out[f"tracking_pos_rmse_{name}_m"] = math.sqrt(squared / duration)
        out[f"tracking_pos_iae_{name}_m_s"] = absolute
    for i, name in enumerate(rpy_names):
        squared = _trapz(samples, lambda sample, j=i: sample[2][j] ** 2)
        absolute = _trapz(samples, lambda sample, j=i: abs(sample[2][j]))
        out[f"tracking_rpy_rmse_{name}_rad"] = math.sqrt(squared / duration)
        out[f"tracking_rpy_iae_{name}_rad_s"] = absolute

    pos_norms = [math.sqrt(sum(value * value for value in sample[1]))
                 for sample in samples]
    rpy_norms = [math.sqrt(sum(value * value for value in sample[2]))
                 for sample in samples]
    out["tracking_peak_pos_error_m"] = max(pos_norms)
    out["tracking_peak_rpy_error_rad"] = max(rpy_norms)
    out["tracking_end_pos_error_m"] = pos_norms[-1]
    out["tracking_end_rpy_error_rad"] = rpy_norms[-1]

    within = []
    for _, pos_error, rpy_error in samples:
        pos_ok = all(abs(value) <= POSITION_SETTLE_TOL_M[i]
                     for i, value in enumerate(pos_error))
        rpy_ok = all(abs(value) <= ORIENTATION_SETTLE_TOL_RAD
                     for value in rpy_error)
        within.append(pos_ok and rpy_ok)
    settling = float("nan")
    # A truncated episode cannot demonstrate that it remained settled through
    # the agreed score window, even if its final recorded sample is in-band.
    if samples[-1][0] >= onset + T_EVAL - WINDOW_TOL:
        suffix_within = True
        for i in range(len(samples) - 1, -1, -1):
            suffix_within = suffix_within and within[i]
            if suffix_within:
                settling = max(0.0, samples[i][0] - onset)
    out["tracking_settling_time_s"] = settling
    return {key: _round(value) for key, value in out.items()}


def _tracking_joint_pd(window: List[dict], tcol: str,
                       onset: float) -> Dict[str, float]:
    """Construct the joint-PD policy's commanded body trajectory.

    The end-to-end policy has no body-pose controller. Its only exogenous
    command is body-frame [vx, vy, yaw_rate], logged by MdlRLJointPD. Anchor the
    planar trajectory and yaw at onset, integrate those commands, and use the
    Unitree recipe's 0.25 m height with level roll/pitch.
    """
    out = {key: float("nan") for key in TRACKING_KEYS}
    if len(window) < 2:
        return out
    anchor_pos = [_col(window[0], COL_POS.format(i)) for i in range(3)]
    anchor_rpy = [_col(window[0], COL_RPY.format(i)) for i in range(3)]
    if any(value is None for value in (*anchor_pos, *anchor_rpy)):
        return out
    desired_x, desired_y = anchor_pos[0], anchor_pos[1]
    desired_yaw = anchor_rpy[2]
    previous_t = _col(window[0], tcol)
    samples = []
    for row in window:
        t = _col(row, tcol)
        command = [_col(row, COL_CMD_VEL_PD.format(i)) for i in range(3)]
        actual_pos = [_col(row, COL_POS.format(i)) for i in range(3)]
        actual_rpy = [_col(row, COL_RPY.format(i)) for i in range(3)]
        values = [t, *command, *actual_pos, *actual_rpy]
        if any(value is None or not math.isfinite(value) for value in values):
            continue
        dt = max(0.0, t - previous_t)
        desired_x += (math.cos(desired_yaw) * command[0] -
                      math.sin(desired_yaw) * command[1]) * dt
        desired_y += (math.sin(desired_yaw) * command[0] +
                      math.cos(desired_yaw) * command[1]) * dt
        desired_yaw += command[2] * dt
        previous_t = t
        pos_error = (actual_pos[0] - desired_x,
                     actual_pos[1] - desired_y,
                     actual_pos[2] - 0.25)
        rpy_error = (actual_rpy[0], actual_rpy[1],
                     _angle_error(actual_rpy[2], desired_yaw))
        samples.append((t, pos_error, rpy_error))
    return _tracking_from_error_samples(samples, onset)


def _tracking_from_error_samples(samples, onset):
    out = {key: float("nan") for key in TRACKING_KEYS}
    if len(samples) < 2:
        return out
    duration = samples[-1][0] - samples[0][0]
    if duration <= 0.0:
        return out
    for i, name in enumerate(("x", "y", "z")):
        out[f"tracking_pos_rmse_{name}_m"] = math.sqrt(
            _trapz(samples, lambda sample, j=i: sample[1][j] ** 2) / duration)
        out[f"tracking_pos_iae_{name}_m_s"] = _trapz(
            samples, lambda sample, j=i: abs(sample[1][j]))
    for i, name in enumerate(("roll", "pitch", "yaw")):
        out[f"tracking_rpy_rmse_{name}_rad"] = math.sqrt(
            _trapz(samples, lambda sample, j=i: sample[2][j] ** 2) / duration)
        out[f"tracking_rpy_iae_{name}_rad_s"] = _trapz(
            samples, lambda sample, j=i: abs(sample[2][j]))
    pos_norms = [math.sqrt(sum(value * value for value in sample[1]))
                 for sample in samples]
    rpy_norms = [math.sqrt(sum(value * value for value in sample[2]))
                 for sample in samples]
    out["tracking_peak_pos_error_m"] = max(pos_norms)
    out["tracking_peak_rpy_error_rad"] = max(rpy_norms)
    out["tracking_end_pos_error_m"] = pos_norms[-1]
    out["tracking_end_rpy_error_rad"] = rpy_norms[-1]
    within = [
        all(abs(value) <= POSITION_SETTLE_TOL_M[i]
            for i, value in enumerate(sample[1])) and
        all(abs(value) <= ORIENTATION_SETTLE_TOL_RAD for value in sample[2])
        for sample in samples
    ]
    settling = float("nan")
    if samples[-1][0] >= onset + T_EVAL - WINDOW_TOL:
        suffix = True
        for i in range(len(samples) - 1, -1, -1):
            suffix = suffix and within[i]
            if suffix:
                settling = max(0.0, samples[i][0] - onset)
    out["tracking_settling_time_s"] = settling
    return {key: _round(value) for key, value in out.items()}


def _percentile(values: List[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _effort(window: List[dict], tcol: str) -> Dict[str, float]:
    """Actual joint effort, mechanical energy, and mechanical CoT metrics."""
    out = {key: float("nan") for key in EFFORT_KEYS}
    samples = []
    for row in window:
        t = _col(row, tcol)
        tau = [_col(row, COL_JOINT_TAU.format(i)) for i in range(12)]
        velocity = [_col(row, COL_JOINT_VEL.format(i)) for i in range(12)]
        x, y = _col(row, COL_POS.format(0)), _col(row, COL_POS.format(1))
        values = [t, x, y, *tau, *velocity]
        if any(value is None or not math.isfinite(value) for value in values):
            continue
        signed_power = [torque * speed for torque, speed in zip(tau, velocity)]
        samples.append((t, tuple(tau), tuple(velocity), x, y,
                        sum(abs(power) for power in signed_power),
                        sum(max(power, 0.0) for power in signed_power)))
    if len(samples) < 2:
        return out

    duration = samples[-1][0] - samples[0][0]
    if duration <= 0.0:
        return out
    all_tau = [torque for sample in samples for torque in sample[1]]
    absolute_tau = [abs(torque) for torque in all_tau]
    out["metric_window_duration_s"] = duration
    out["horizontal_displacement_m"] = math.hypot(
        samples[-1][3] - samples[0][3], samples[-1][4] - samples[0][4])
    out["torque_rms_Nm"] = math.sqrt(
        sum(torque * torque for torque in all_tau) / len(all_tau))
    out["torque_p95_abs_Nm"] = _percentile(absolute_tau, 0.95)
    out["torque_peak_abs_Nm"] = max(absolute_tau)
    saturated_samples = 0
    for sample in samples:
        for joint, torque in enumerate(sample[1]):
            if abs(torque) >= 0.99 * TORQUE_LIMIT_NM[joint % 3]:
                saturated_samples += 1
    out["torque_saturation_fraction"] = saturated_samples / len(all_tau)

    rates = []
    for left, right in zip(samples, samples[1:]):
        dt = right[0] - left[0]
        if dt > 1e-9:
            rates.extend((right[1][i] - left[1][i]) / dt for i in range(12))
    if rates:
        out["torque_rate_rms_Nm_s"] = math.sqrt(
            sum(rate * rate for rate in rates) / len(rates))

    for name, offset in (("abad", 0), ("hip", 1), ("knee", 2)):
        values = [abs(sample[1][joint]) for sample in samples
                  for joint in range(offset, 12, 3)]
        out[f"torque_rms_{name}_Nm"] = math.sqrt(
            sum(value * value for value in values) / len(values))
        out[f"torque_peak_{name}_Nm"] = max(values)

    energy_abs = _trapz(samples, lambda sample: sample[5])
    energy_positive = _trapz(samples, lambda sample: sample[6])
    out["mech_energy_abs_J"] = energy_abs
    out["mech_energy_positive_J"] = energy_positive
    out["mech_power_abs_mean_W"] = energy_abs / duration
    out["mech_power_positive_mean_W"] = energy_positive / duration
    distance = out["horizontal_displacement_m"]
    if distance >= MIN_COT_DISTANCE_M:
        denominator = ROBOT_MASS_KG * GRAVITY_M_S2 * distance
        out["mechanical_cot_abs"] = energy_abs / denominator
        out["mechanical_cot_positive"] = energy_positive / denominator
    return {key: _round(value) for key, value in out.items()}


def _col(r: dict, col: str):
    """Float value of column `col` in row `r`, or None if absent/blank."""
    v = r.get(col)
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def _response_window(rows: List[dict], onset: float) -> List[dict]:
    tcol = time_col(rows)
    return [r for r in rows
            if r.get(tcol) not in (None, "")
            and onset <= float(r[tcol]) <= onset + T_RESPONSE]


def _transient(rows: List[dict], onset: float,
               window: List[dict]) -> Dict[str, float]:
    """Peak transient response in [onset, onset+T_RESPONSE].

    RPY peaks are SIGNED deviations from the value at onset (so the sign encodes
    which way the body tilted relative to the push); t_* are seconds after onset.
    peak_footcmd_disp_* is the max Euclidean displacement of each foot's commanded
    position (the swing target) from its value at onset. resid_rpy_end is the RPY
    magnitude at the end of the full T_EVAL window (near 0 == recovered upright).
    """
    out = {k: float("nan") for k in TRANSIENT_KEYS}
    tcol = time_col(rows)
    resp = _response_window(rows, onset)
    if not resp:
        return out

    def peak_dev(col: str):
        base = _col(resp[0], col)
        if base is None:
            return float("nan"), float("nan")
        best_t, best_d = float("nan"), 0.0
        seen = False
        for r in resp:
            v = _col(r, col)
            if v is None:
                continue
            d = v - base
            if not seen or abs(d) > abs(best_d):
                best_d, best_t, seen = d, float(r[tcol]) - onset, True
        return best_d, best_t

    out["peak_roll"], out["t_peak_roll"] = peak_dev(COL_ROLL)
    out["peak_pitch"], out["t_peak_pitch"] = peak_dev(COL_PITCH)
    out["peak_yaw"], out["t_peak_yaw"] = peak_dev(COL_YAW)

    # residual orientation magnitude at end of the survival window
    if window:
        r_end = window[-1]
        rpy = [_col(r_end, c) for c in (COL_ROLL, COL_PITCH, COL_YAW)]
        if all(v is not None for v in rpy):
            out["resid_rpy_end"] = round(math.sqrt(sum(v * v for v in rpy)), 6)

    for leg, (a, b, c) in LEG_SLICES.items():
        cols = [COL_FOOTCMD.format(a), COL_FOOTCMD.format(b), COL_FOOTCMD.format(c)]
        base = [_col(resp[0], col) for col in cols]
        if any(v is None for v in base):
            continue
        peak = 0.0
        for r in resp:
            cur = [_col(r, col) for col in cols]
            if any(v is None for v in cur):
                continue
            disp = math.sqrt(sum((cur[i] - base[i]) ** 2 for i in range(3)))
            peak = max(peak, disp)
        out[f"peak_footcmd_disp_{leg}"] = round(peak, 6)

    for k in ("peak_roll", "peak_pitch", "peak_yaw",
              "t_peak_roll", "t_peak_pitch", "t_peak_yaw"):
        if out[k] == out[k]:  # not NaN
            out[k] = round(out[k], 6)
    return out


def action_metrics(rows: List[dict], onset: float) -> Dict[str, float]:
    """RL-only: peak policy action reaction in [onset, onset+T_RESPONSE].

    Uses the raw (normalized ~[-1,1]) action logged as rl_dbg_action[*]. Returns
    NaN for every key when the action columns are absent (e.g. a WBIC log).
    """
    out = {k: float("nan") for k in RL_ACTION_KEYS}
    resp = _response_window(rows, onset)
    if not resp:
        return out

    def peak_norm(idxs) -> float:
        best = float("nan")
        for r in resp:
            comps = [_col(r, COL_ACTION.format(i)) for i in idxs]
            if any(v is None for v in comps):
                return float("nan")
            n = math.sqrt(sum(v * v for v in comps))
            best = n if (best != best or n > best) else best
        return best

    for leg, idxs in LEG_ACTION_FOOTSTEP.items():
        out[f"peak_action_footstep_{leg}"] = _round(peak_norm(idxs))
    out["peak_action_vres_xy"] = _round(peak_norm((0, 1)))
    out["peak_action_vres_yaw"] = _round(peak_norm((2,)))
    return out


def _round(x: float) -> float:
    return round(x, 6) if x == x else x


def metrics_from_log(path: Path) -> Dict[str, float]:
    """Load a logs.csv and compute metrics (WBIC host path convenience)."""
    if not path.exists():
        return empty_metrics()
    return compute_metrics(_load_rows(path))
