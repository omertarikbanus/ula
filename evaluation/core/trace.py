#!/usr/bin/env python3
"""
trace.py — Archive a downsampled, column-subset timeseries per run + cell meta.

The full sim log has hundreds of columns; we only keep the channels needed to
correlate the response (RPY, foot command = swing target, actual foot, contact,
and the RL action) with the disturbance (onset + applied world-space force).

Downsampling: FULL rate in a window around onset (where the transient lives),
decimated elsewhere — so time-series overlays stay sharp without huge files.
Only a few runs per cell are archived (the summary metrics cover every run).
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from . import metrics as M
from .forces import FORCE_BODY

APPLIED_WORLD_FORCE_COLS: List[str] = [
    f"MdlSimDriver_external_force_applied_world[{i}]" for i in range(3)
]

# Columns kept in every archived trace (present in both WBIC and RL logs).
# Keep BOTH the sim-time axis (M.COL_TIME) and the wall-clock "time" for reference.
TRACE_COLS_COMMON: List[str] = (
    [M.WALL_TIME_COL, M.COL_TIME, M.ONSET_COLUMN, M.ONSET_PHASE_COLUMN,
     "supervisor_state", "supervisor_control_mode",
     "MdlConvexMPC_mpc_run", "MdlConvexMPC_mpc_control_mode",
     "MdlStateEstimator_p[0]", "MdlStateEstimator_p[1]", M.COL_Z,
     M.COL_ROLL, M.COL_PITCH, M.COL_YAW,
     "MdlStateEstimator_vWorld[0]", "MdlStateEstimator_vWorld[1]",
     "MdlStateEstimator_vWorld[2]"]
    + APPLIED_WORLD_FORCE_COLS
    + [M.COL_TRUTH_POS.format(i) for i in range(3)]
    + [M.COL_TRUTH_RPY.format(i) for i in range(3)]
    + [M.COL_TRUTH_VEL.format(i) for i in range(3)]
    + [M.COL_TRUTH_BASE_CONTACT]
    + [f"MdlStateEstimator_contact[{i}]" for i in range(4)]
    + [f"MdlConvexMPC_mpc_contact[{i}]" for i in range(4)]
    + [f"MdlConvexMPC_mpc_body_pos_cmd[{i}]" for i in range(3)]
    + [f"MdlConvexMPC_mpc_body_vel_cmd[{i}]" for i in range(3)]
    + [f"MdlConvexMPC_mpc_body_rpy_cmd[{i}]" for i in range(3)]
    + [M.COL_FOOTCMD.format(i) for i in range(12)]         # swing target (cmd)
    + [f"MdlWBIC_wbc_foot_pos[{i}]" for i in range(12)]     # actual foot pos
    + [f"MdlWBIC_wbc_contact_est[{i}]" for i in range(4)]
    + [f"MdlWBIC_wbc_Fr_des[{i}]" for i in range(12)]
    + [f"MdlWBIC_wbc_Fr[{i}]" for i in range(12)]
    # Actual simulator-side joint effort channels used for torque, mechanical
    # power, energy, and CoT auditing.  Feedforward torque is kept separately
    # so command allocation can be inspected without treating it as measured
    # actuator effort.
    + [M.COL_JOINT_TAU.format(i) for i in range(12)]
    + [M.COL_JOINT_VEL.format(i) for i in range(12)]
    + [f"MdlLegController_tau_ff[{i}]" for i in range(12)]
)
# RL-only columns (absent in a WBIC trace).
TRACE_COLS_RL: List[str] = (
    [M.COL_ACTION.format(i) for i in range(25)]  # [23] height residual, [24] phase delta
    + [M.COL_POS_CMD_RL.format(i) for i in range(3)]
    + [M.COL_RPY_CMD_RL.format(i) for i in range(3)]
    + [M.COL_CMD_VEL_PD.format(i) for i in range(3)]
    + [f"MdlRLJointPD_q_des[{i}]" for i in range(12)]
)

# Full-rate window around onset (s), and decimation factor outside it.
FULL_WINDOW = (-0.3, 2.0)
DECIM = 5


@dataclass(frozen=True)
class ForceAuditSettings:
    """Numeric force-delivery tolerances, injectable by the tuning protocol."""

    active_relative_threshold: float = 1e-7
    force_norm_absolute_tolerance_N: float = 1e-3
    force_norm_relative_tolerance: float = 1e-3
    duration_sample_period_multiplier: float = 2.0
    duration_relative_tolerance: float = 0.01
    impulse_sample_period_multiplier: float = 2.0
    impulse_relative_tolerance: float = 0.01
    disabled_force_absolute_tolerance_N: float = 1e-9


def downsample(rows: List[dict], onset: float) -> List[dict]:
    """Keep full rate in [onset+FULL_WINDOW], every DECIM-th row elsewhere.

    Uses the sim-time axis (same clock as onset) so the full-rate window brackets
    the actual push, not a wall-clock-offset region.
    """
    tcol = M.time_col(rows)
    lo, hi = onset + FULL_WINDOW[0], onset + FULL_WINDOW[1]
    out = []
    for i, r in enumerate(rows):
        t = M._col(r, tcol)
        if t is None:
            continue
        if lo <= t <= hi or (i % DECIM == 0):
            out.append(r)
    return out


def write_trace(rows: List[dict], out_path: Path, onset: float,
                include_rl: bool = False) -> bool:
    """Write a subset+downsampled trace CSV. True if written."""
    if not rows:
        return False
    cols = list(TRACE_COLS_COMMON)
    if include_rl:
        cols += TRACE_COLS_RL
    # keep only columns that actually exist in the log
    present = [c for c in cols if c in rows[0]]
    kept = downsample(rows, onset)
    if not kept:
        return False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=present, extrasaction="ignore")
        w.writeheader()
        for r in kept:
            w.writerow({c: r.get(c, "") for c in present})
    return True


def audit_applied_force(
    rows: List[dict],
    spec,
    settings: ForceAuditSettings = ForceAuditSettings(),
) -> Dict[str, object]:
    """Validate and summarize the force actually delivered in a trace.

    This is deliberately based on the simulator's applied-world-force logs,
    not on the requested TOML values.  It therefore catches stale binaries,
    missing log channels, incorrect frame plumbing, and truncated pulses before
    a completed summary can be accepted as a valid force experiment.
    """
    enabled = bool(spec.enable and spec.mode != "off")
    base = {
        "enabled": enabled,
        "mode": spec.mode,
        "force_frame": spec.frame,
        "status": "disabled" if not enabled else "channels_present",
    }
    if not rows:
        raise RuntimeError("cannot audit applied force: trace is empty")

    missing = [c for c in APPLIED_WORLD_FORCE_COLS if c not in rows[0]]
    if missing:
        raise RuntimeError(
            "cannot audit applied force: missing simulator log channel(s): "
            + ", ".join(missing)
        )
    if M.SIM_TIME_COL not in rows[0]:
        raise RuntimeError(
            f"cannot audit applied force without {M.SIM_TIME_COL!r}"
        )

    samples = []
    for row in rows:
        try:
            t = float(row[M.SIM_TIME_COL])
            vector = tuple(float(row[c]) for c in APPLIED_WORLD_FORCE_COLS)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("non-numeric applied-force trace value") from exc
        if not math.isfinite(t) or not all(math.isfinite(v) for v in vector):
            raise RuntimeError("non-finite applied-force trace value")
        norm = math.sqrt(sum(v * v for v in vector))
        samples.append((t, vector, norm))

    if not enabled:
        max_norm = max((sample[2] for sample in samples), default=0.0)
        if max_norm > settings.disabled_force_absolute_tolerance_N:
            raise RuntimeError(
                "disabled-force cell logged a nonzero applied force: "
                f"maximum norm {max_norm:g} N"
            )
        base.update({
            "status": "validated",
            "sample_count": len(samples),
            "active_sample_count": 0,
            "force_norm_max_N": max_norm,
            "integrated_impulse_Ns": 0.0,
        })
        return base

    # Random-force diagnostics cannot be checked against one known impulse,
    # but requiring the channels still proves that the instrumented binary ran.
    if spec.mode != "fixed":
        base["sample_count"] = len(samples)
        return base

    if getattr(spec, "disturbance", "force") == "velocity":
        # A velocity kick applies no force, so there is no impulse to integrate
        # and the audit below cannot apply. The driver logs the applied
        # disturbance vector into the same channel, carrying Δv in m/s rather
        # than Newtons, so the delivery check is that its peak magnitude equals
        # the requested kick -- the velocity analogue of the impulse check.
        peak = max((sample[2] for sample in samples), default=0.0)
        requested = float(spec.push_velocity)
        tolerance = max(settings.disabled_force_absolute_tolerance_N,
                        requested * settings.impulse_relative_tolerance)
        if abs(peak - requested) > tolerance:
            raise RuntimeError(
                f"delivered velocity kick differs from request: expected "
                f"{requested:g} m/s, measured peak {peak:g} m/s")
        base.update({
            "status": "validated_velocity_kick",
            "disturbance": "velocity",
            "requested_push_velocity_mps": requested,
            "delivered_push_velocity_mps": peak,
            "push_semantics": spec.push_semantics,
            "sample_count": len(samples),
        })
        return base

    expected_norm = float(spec.force_magnitude)
    active_threshold = max(
        settings.disabled_force_absolute_tolerance_N,
        expected_norm * settings.active_relative_threshold,
    )
    active = [sample for sample in samples if sample[2] > active_threshold]
    if expected_norm == 0.0:
        if active:
            raise RuntimeError("zero-force cell logged a nonzero applied force")
        base.update({
            "status": "validated",
            "active_sample_count": 0,
            "integrated_impulse_Ns": 0.0,
        })
        return base
    if len(active) < 2:
        raise RuntimeError("configured force pulse was absent or too short to audit")

    active_times = [sample[0] for sample in active]
    active_vectors = [sample[1] for sample in active]
    active_norms = [sample[2] for sample in active]
    active_dts = [b - a for a, b in zip(active_times, active_times[1:])
                  if b > a]
    if not active_dts:
        raise RuntimeError("applied-force trace has no increasing simulator time")
    sample_period = statistics.median(active_dts)
    if sample_period <= 0.0:
        raise RuntimeError("invalid applied-force sample period")

    norm_tolerance = max(
        settings.force_norm_absolute_tolerance_N,
        expected_norm * settings.force_norm_relative_tolerance,
    )
    norm_error = max(abs(norm - expected_norm) for norm in active_norms)
    if norm_error > norm_tolerance:
        raise RuntimeError(
            f"applied force magnitude differs from request: expected "
            f"{expected_norm:g} N, max error {norm_error:g} N"
        )

    component_min = [min(v[i] for v in active_vectors) for i in range(3)]
    component_max = [max(v[i] for v in active_vectors) for i in range(3)]
    if spec.frame == "world":
        expected_vector = spec.force_vector
        component_error = max(
            abs(v[i] - expected_vector[i])
            for v in active_vectors for i in range(3)
        )
        if component_error > norm_tolerance:
            raise RuntimeError(
                "world-frame applied-force vector differs from request: "
                f"max component error {component_error:g} N"
            )
    elif spec.frame == "body_latched_at_onset":
        component_spread = max(
            component_max[i] - component_min[i] for i in range(3)
        )
        if component_spread > norm_tolerance:
            raise RuntimeError(
                "latched body-frame force rotated during the pulse: "
                f"max component spread {component_spread:g} N"
            )

    measured_duration = len(active) * sample_period
    integrated_impulse = sum(active_norms) * sample_period

    # An RL episode terminates the moment the robot is judged fallen, so a
    # large impulse can end the episode part-way through its own pulse: the log
    # simply stops while the force is still being applied. That is a truncated
    # RECORDING of a correctly delivered force, not a delivery fault, so the
    # duration and integrated-impulse equality checks do not apply. (WBIC never
    # hits this -- its sim runs to exit_time whether or not the robot falls.)
    # The magnitude and frame checks above still ran over every active sample.
    log_end = max(float(row[M.SIM_TIME_COL]) for row in rows)
    truncated = (log_end - active_times[-1]) <= 2.0 * sample_period
    if truncated:
        base.update({
            "status": "validated_truncated",
            "truncated_by_episode_end": True,
            "active_sample_count": len(active),
            "first_active_time_s": active_times[0],
            "last_active_time_s": active_times[-1],
            "log_end_time_s": log_end,
            "sample_period_s": sample_period,
            "measured_duration_s": measured_duration,
            "requested_duration_s": float(spec.on_duration),
            "delivered_impulse_Ns": integrated_impulse,
            "requested_impulse_Ns": float(spec.impulse),
            "force_norm_min_N": min(active_norms),
            "force_norm_max_N": max(active_norms),
        })
        return base

    duration_tolerance = max(
        settings.duration_sample_period_multiplier * sample_period,
        float(spec.on_duration) * settings.duration_relative_tolerance,
    )
    if abs(measured_duration - float(spec.on_duration)) > duration_tolerance:
        raise RuntimeError(
            f"applied pulse duration differs from request: expected "
            f"{spec.on_duration:g} s, measured {measured_duration:g} s"
        )
    impulse_tolerance = max(
        settings.impulse_sample_period_multiplier * expected_norm * sample_period,
        float(spec.impulse) * settings.impulse_relative_tolerance,
    )
    if abs(integrated_impulse - float(spec.impulse)) > impulse_tolerance:
        raise RuntimeError(
            f"delivered impulse differs from request: expected {spec.impulse:g} "
            f"N.s, measured {integrated_impulse:g} N.s"
        )

    base.update({
        "status": "validated",
        "active_sample_count": len(active),
        "first_active_time_s": active_times[0],
        "last_active_time_s": active_times[-1],
        "sample_period_s": sample_period,
        "measured_duration_s": measured_duration,
        "force_norm_min_N": min(active_norms),
        "force_norm_max_N": max(active_norms),
        "component_min_N": component_min,
        "component_max_N": component_max,
        "integrated_impulse_Ns": integrated_impulse,
    })
    return base


def cell_meta_dict(spec, controller_tag: str,
                   extra: Dict[str, object] | None = None) -> Dict[str, object]:
    """Build the self-describing metadata payload for one evaluation cell.

    Traces include the force actually applied in world coordinates.  The
    configured vector below remains useful because body-frame forces cannot be
    reconstructed from cell-level metadata alone.
    """
    spec.validate_frame()
    fx, fy, fz = spec.force_vector if (spec.enable and spec.mode == "fixed") \
        else (0.0, 0.0, 0.0)
    meta = {
        "cell": spec.cell_name,
        "controller_tag": controller_tag,
        "enabled": bool(spec.enable and spec.mode != "off"),
        "mode": spec.mode,
        "direction": spec.direction,
        "force_frame": spec.frame,
        "disturbance": getattr(spec, "disturbance", "force"),
        "impulse_Ns": spec.impulse,
        "push_velocity_mps": getattr(spec, "push_velocity", 0.0),
        # Identity-bearing: "set" OVERWRITES the base velocity while "add"
        # superposes on it, so the same push_velocity_mps is a different
        # disturbance under each. Measured difference reaches 50 points of
        # survival on one cell, so a cell measured under one semantics must
        # never be reused for the other by --skip-existing.
        "push_semantics": getattr(spec, "push_semantics", "add"),
        # Recorded but deliberately NOT identity-bearing, unlike
        # push_semantics. On the pooled path `randomize_init` used to mean
        # commanded-speed jitter alone and now also covers base pose and joint
        # angles, so the key says what was actually perturbed. It does not gate
        # --skip-existing because the perturbation it adds is the one
        # initstate.py measured as NOT surviving to push time (two seeds agree
        # to 4e-4 m/s in lateral velocity at t = 7 s). push_semantics gates
        # because its measured effect reaches 50 survival points; this one's is
        # in the fourth decimal. Gating on it would invalidate every existing
        # cell over a difference the harness cannot resolve. Same call, and the
        # same reasoning, as observation_dim in runner.py.
        "init_perturbation": getattr(spec, "init_perturbation", None),
        "force_N": round(spec.force_magnitude, 4),
        "force_vector_N": [round(fx, 4), round(fy, 4), round(fz, 4)],
        "force_vector_frame": spec.frame,
        "configured_force_vector_N": [round(fx, 4), round(fy, 4), round(fz, 4)],
        "applied_world_force_columns": APPLIED_WORLD_FORCE_COLS,
        "nominal_applied_world_force_N": (
            [round(fx, 4), round(fy, 4), round(fz, 4)]
            if spec.frame == "world" else None
        ),
        "on_duration_s": spec.on_duration,
        "off_duration_s": spec.off_duration,
        "onset_phase": spec.onset_phase,
        "onset_cycle": spec.onset_cycle,
        "force_seed_base": spec.seed,
        "random_force_max_N": list(spec.force_max),
        "extra_force_config": dict(spec.extra),
        "body": FORCE_BODY,
    }
    if extra:
        meta.update(extra)
    return meta


def write_cell_meta(spec, out_path: Path, controller_tag: str,
                    extra: Dict[str, object] | None = None) -> None:
    """Write the payload from :func:`cell_meta_dict` as ``cell_meta.json``."""
    meta = cell_meta_dict(spec, controller_tag, extra=extra)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(meta, indent=2) + "\n")
