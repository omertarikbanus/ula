#!/usr/bin/env python3
"""
initstate.py — Per-run initial-state perturbation for the evaluation harness.

Why this exists: the only RNG inside MdlSimDriver is the external-force stream,
and the RL env's Reset() is deliberately deterministic. Without this module
every run of a cell replays the *same* trajectory and differs only in when the
push lands, so N runs are N samples of one trajectory rather than N independent
episodes — survival rates get confidence intervals they have not earned, and any
quirk of that one trajectory shows up as a systematic effect.

The perturbation is drawn from a distribution that is exactly mirror-symmetric
about the robot's x-z plane: lateral position, yaw and roll are drawn from
intervals centred on zero. A distribution that was not mirror-symmetric would
inject exactly the left/right bias this harness is trying to measure.

Two kinds of perturbation are applied, and only one of them survives:

* Initial pose. Measured effect at t = 7 s: two different seeds agree to
  4e-4 m/s in lateral velocity and 1e-4 rad in roll. The trot is a strong
  attractor and its phase is driven by the controller's iteration counter
  rather than by the physical state, so initial-pose jitter is essentially
  gone by the time the push lands. It is kept because it decorrelates absolute
  position at no cost, but it must not be relied on for independence.
* Commanded forward speed. This shifts the limit cycle the robot converges to,
  so it persists all the way to the push and genuinely varies the pre-push
  state. It is purely longitudinal, so it cannot bias a left/right comparison.

Even with both, a settled gait has essentially one free variable at push time —
gait phase — and the force-onset draw already samples that uniformly. Treat the
run count as a sample over (phase, speed), not as N independent episodes.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

# Perturbation half-ranges (uniform, symmetric about zero).
POS_XY = 0.010          # m   — initial base x/y offset
YAW = 0.020             # rad — initial heading (~1.1 deg)
ROLL = 0.010            # rad — initial roll (~0.6 deg)
PITCH = 0.010           # rad — initial pitch
LEG_DEG = 1.0           # deg — per-joint offset on the nominal leg pose
# Commanded forward speed jitter. Longitudinal only, so it is mirror-neutral.
# Wide enough to move the limit cycle, narrow enough to stay in the regime the
# controller is tuned for and the RL policies were trained at (0.8 m/s).
SPEED = 0.05            # m/s
NOMINAL_SPEED = 0.8     # m/s — config/default/control_params.toml left_stick

# The nominal per-leg pose the sim configs use; perturbed around this.
NOMINAL_LEG_DEG: Tuple[float, float, float] = (10.0, -80.0, 150.0)

# Base poses, mirroring the two default sim configs. WBIC starts folded on the
# ground and stands up (config/robots/sim/simulation.toml); the RL runtime
# starts already standing (config/robots/sim/envpool.toml). Keep in sync with
# those files — a mismatch would silently change the nominal trajectory rather
# than perturb it.
BASE_POSE = {
    "wbic": ((0.0, 0.0, 0.05), (10.0, -80.0, 150.0)),
    "rl":   ((0.0, 0.0, 0.30), (10.0, -50.0, 90.0)),
}


def _uniform(rng: random.Random, half_range: float) -> float:
    return rng.uniform(-half_range, half_range)


def perturbation(seed: int,
                 nominal_leg_deg: Tuple[float, float, float] = NOMINAL_LEG_DEG,
                 nominal_speed: float = NOMINAL_SPEED
                 ) -> Dict[str, object]:
    """Draw one mirror-symmetric initial-state perturbation for `seed`.

    Returned as plain numbers so callers can emit them as TOML or record them in
    cell metadata. `initial_position` z is left at the config default: only the
    horizontal pose and joint angles are perturbed, so the stand-up sequence is
    unchanged.
    """
    rng = random.Random(seed)
    abad, hip, knee = nominal_leg_deg
    return {
        "dx": _uniform(rng, POS_XY),
        "dy": _uniform(rng, POS_XY),
        "roll_deg": _uniform(rng, ROLL) * 180.0 / 3.141592653589793,
        "pitch_deg": _uniform(rng, PITCH) * 180.0 / 3.141592653589793,
        "yaw_deg": _uniform(rng, YAW) * 180.0 / 3.141592653589793,
        "leg_deg": [abad + _uniform(rng, LEG_DEG),
                    hip + _uniform(rng, LEG_DEG),
                    knee + _uniform(rng, LEG_DEG)],
        "speed": nominal_speed + _uniform(rng, SPEED),
    }


def speed_lines(kind: str, speed: float) -> List[str]:
    """The commanded-speed override for one backend.

    The two runtimes take their speed command from different places, so a
    single section cannot serve both: WBIC reads the synthetic gamepad
    (`[desired_state] left_stick`, MdlDesiredState.cc:105), while the RL
    command source in policy mode builds its command as
    `policy_base_velocity + policy residual` (MdlRLCommandSource.cc:331).
    `desired_velocity` is emitted too; it only takes effect in the fixed-TOML
    mode, so it keeps the two consistent if the mode is ever switched.
    """
    if kind == "wbic":
        return ["[desired_state]", f"left_stick = [0.0, {speed:.5f}]"]
    if kind == "rl":
        return [
            "[rl_command_source]",
            # Evaluation sweeps command one fixed, seed-derived speed.  The
            # training config enables per-reset velocity randomization, which
            # would otherwise replace policy_base_velocity after this stub is
            # parsed and make WBIC/RL runs incomparable.
            "policy_random_velocity_enabled = false",
            f"desired_velocity = [{speed:.5f}, 0.0, 0.0]",
            f"policy_base_velocity = [{speed:.5f}, 0.0, 0.0]",
        ]
    raise ValueError(f"unknown backend {kind!r}; expected wbic or rl")


def lines_for(kind: str, seed: int,
              nominal_speed: float = NOMINAL_SPEED) -> List[str]:
    """Full per-run override for a backend key in BASE_POSE ("wbic" or "rl").

    `nominal_speed` defaults to NOMINAL_SPEED, so every existing caller emits
    byte-identical TOML. It exists only so a cell can be commanded at the
    paper's 0.7 m/s nominal-locomotion anchor without editing the constant
    that every other run reads.
    """
    if kind not in BASE_POSE:
        raise ValueError(f"unknown backend {kind!r}; expected {list(BASE_POSE)}")
    position, leg = BASE_POSE[kind]
    speed = float(perturbation(seed, leg, nominal_speed)["speed"])
    return toml_lines(seed, position, leg) + speed_lines(kind, speed)


def toml_lines(seed: int, base_position: Tuple[float, float, float],
               nominal_leg_deg: Tuple[float, float, float] = NOMINAL_LEG_DEG
               ) -> List[str]:
    """`[simulation]` key lines applying `perturbation(seed)` to a base pose.

    Emitted after the force keys so they win over the defaults in
    simulation.toml / envpool.toml, exactly like the force overrides do.
    """
    p = perturbation(seed, nominal_leg_deg)
    bx, by, bz = base_position
    leg = ", ".join(f"{v:.4f}" for v in p["leg_deg"])  # type: ignore[arg-type]
    return [
        f"initial_position = [{bx + float(p['dx']):.5f}, "
        f"{by + float(p['dy']):.5f}, {bz}]",
        f"initial_roll = {float(p['roll_deg']):.5f}",
        f"initial_pitch = {float(p['pitch_deg']):.5f}",
        f"initial_yaw = {float(p['yaw_deg']):.5f}",
        f"initial_leg_joint_deg = [{leg}]",
    ]
