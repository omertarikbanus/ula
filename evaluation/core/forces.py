#!/usr/bin/env python3
"""
forces.py — Runtime disturbance specification and config injection.

The ONLY things that vary per run are the disturbance parameters. Everything
else is fixed in one default config file per controller (simulation.toml for
WBIC, envpool.toml for RL). This module turns a small ForceSpec into the runtime
override text each controller needs, so we never commit per-cell TOML files.

The current paper protocol uses one instantaneous additive base-velocity change
in m/s. The legacy reproduction mode uses one square force pulse of
ON_DURATION seconds, with impulse J in N.s and peak force F = J / dt.
"""

from __future__ import annotations

import math
import re
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# --- Impulse timing -------------------------------------------------------
# A single 0.2 s pulse, then off for the rest of the episode (off_duration
# large so period = on+off never re-fires). This is the semantics decoded from
# MdlSimDriver.cc _updateExternalForce "fixed" branch.
ON_DURATION = 0.2      # s   — pulse width
OFF_DURATION = 100.0   # s   — effectively single-shot within an episode

# Unit direction vectors. +X forward, +Y left, +Z up in the coordinate frame
# selected by ForceSpec.frame.
DIRS: Dict[str, Tuple[float, float, float]] = {
    "fwd":   (1.0, 0.0, 0.0),
    "back":  (-1.0, 0.0, 0.0),
    "left":  (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "up":    (0.0, 0.0, 1.0),
    "down":  (0.0, 0.0, -1.0),
}
DIR_ORDER: List[str] = ["fwd", "back", "left", "right", "up", "down"]

# Onset is a gait PHASE, latched by the simulator when its scheduler's
# normalised phase crosses the drawn target. Nothing here is in seconds and no
# gait period is measured: under RL the period is a policy output
# (MdlRLCommandSource::setPolicyPhaseDelta), so it is not a robot constant.
#
# ONSET_CYCLE gates the push until whole gait cycles have completed, so the
# robot is on its limit cycle rather than mid-startup. Counted in cycles, never
# seconds.
ONSET_CYCLE = 3        # whole gait cycles to complete before the push may land
# Keep these values in lock-step with MdlSimDriver's external_force_frame
# parser.  `world` preserves the historical harness behavior.
FORCE_FRAMES: Tuple[str, ...] = (
    "world",
    "body_latched_at_onset",
    "body_continuous",
)
# Yaw wanders by up to ~0.14 rad during a run, so a world-frame "left" push is
# not purely lateral by the time it lands. Latching the body frame at onset
# makes the direction labels mean what they say while keeping the applied world
# vector constant through the pulse (auditable via
# MdlSimDriver_external_force_applied_world).
DEFAULT_FRAME = "body_latched_at_onset"

# The active evaluation configs load the Go2 MuJoCo model. Emit the target in
# every runtime override instead of relying on a driver fallback.
FORCE_BODY = "go2/base_link_inertia"

# The RL default config to %include in the runtime stub (the EnvPool runtime has
# no -c override, so we include+override). This is a BARE filename because the
# stub is written INTO config/robots/sim/ (see _rl_eval.TMP_CONFIG): the runtime
# adds the stub's parent dir to the include search path, so envpool.toml — and
# its own relative `%include simulation.toml` — both resolve there.
#
# QC_RL_BASE_CONFIG swaps in a different base so a variant of the RL runtime can
# be evaluated without editing the shared envpool.toml. It must name a file in
# that same directory, since the include search path is the stub's parent.
RL_BASE_CONFIG = os.environ.get("QC_RL_BASE_CONFIG", "envpool.toml")


@dataclass
class ForceSpec:
    """A force pulse or velocity change to inject at runtime.

    For the current protocol, use disturbance="velocity", direction, and
    push_velocity. For legacy impulse reproduction, use disturbance="force",
    direction, and impulse. For an undisturbed control cell, set enable=False.
    """
    enable: bool = True
    mode: str = "fixed"                 # "fixed" | "random" | "off"
    direction: str = "fwd"             # key into DIRS (fixed mode)
    impulse: float = 0.0               # N·s  (fixed mode; force = impulse/on_duration)
    # Disturbance TYPE. "force" sweeps impulse in N·s. "velocity" sweeps an
    # instantaneous base-velocity kick in m/s (legged_gym's `_push_robots`),
    # in which case `push_velocity` carries the magnitude and `impulse` is
    # unused. on_duration then only schedules the window, it is not a divisor.
    disturbance: str = "force"         # "force" | "velocity"
    push_velocity: float = 0.0         # m/s (velocity disturbance)
    push_semantics: str = "add"        # "add" (true delta-v) | "set" (legged_gym)
    on_duration: float = ON_DURATION   # s
    off_duration: float = OFF_DURATION  # s
    # Onset gait phase. None means "the simulator draws U(0,1) per episode";
    # a value in [0,1) pins it. left/right cells share it, so a pair starts
    # from the same pre-push state by construction.
    onset_phase: "float | None" = None
    onset_cycle: int = ONSET_CYCLE
    seed: int = 42
    # random-mode only (unused for impulse sweep; kept for ablation/inspect):
    force_max: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    extra: Dict[str, object] = field(default_factory=dict)
    # Appended to preserve positional compatibility with the original fields.
    frame: str = DEFAULT_FRAME          # key into FORCE_FRAMES

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Reject values the simulator would otherwise coerce or misinterpret.

        The native parser has several permissive fallbacks.  Experiments must
        fail before launch instead of silently relying on those fallbacks.
        """
        self.validate_frame()
        if self.mode not in ("fixed", "random", "off"):
            raise ValueError(
                f"unknown force mode {self.mode!r}; expected fixed, random, or off"
            )
        if self.direction not in DIRS:
            raise ValueError(
                f"unknown direction {self.direction!r}; expected {list(DIRS)}"
            )

        numeric = {
            "impulse": self.impulse,
            "on_duration": self.on_duration,
            "off_duration": self.off_duration,
        }
        for name, value in numeric.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.impulse < 0.0:
            raise ValueError("impulse must be nonnegative")
        if self.disturbance not in ("force", "velocity"):
            raise ValueError(
                f"unknown disturbance {self.disturbance!r}; expected force or velocity"
            )
        if self.push_semantics not in ("set", "add"):
            raise ValueError(
                f"unknown push_semantics {self.push_semantics!r}; expected set or add"
            )
        if not math.isfinite(float(self.push_velocity)):
            raise ValueError("push_velocity must be finite")
        if self.push_velocity < 0.0:
            raise ValueError("push_velocity must be nonnegative")
        if self.on_duration <= 0.0:
            raise ValueError("on_duration must be positive")
        if self.off_duration < 0.0:
            raise ValueError("off_duration must be nonnegative")
        if self.onset_phase is not None and not 0.0 <= self.onset_phase < 1.0:
            raise ValueError("onset_phase must lie in [0, 1)")
        if isinstance(self.onset_cycle, bool) or not isinstance(self.onset_cycle, int):
            raise TypeError("onset_cycle must be an integer")
        if self.onset_cycle < 0:
            raise ValueError("onset_cycle must be nonnegative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if not 0 <= self.seed <= 0xFFFFFFFF:
            raise ValueError("seed must fit the simulator's unsigned 32-bit seed")
        if len(self.force_max) != 3:
            raise ValueError("force_max must contain exactly three components")
        for value in self.force_max:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("force_max components must be real numbers")
            if not math.isfinite(float(value)) or value < 0.0:
                raise ValueError("force_max components must be finite and nonnegative")

    def validate_frame(self) -> None:
        """Reject frame spellings the simulator would not understand."""
        if self.frame not in FORCE_FRAMES:
            raise ValueError(
                f"unknown force frame {self.frame!r}; expected {list(FORCE_FRAMES)}"
            )

    # -- derived --------------------------------------------------------
    @property
    def force_magnitude(self) -> float:
        """Peak force in Newtons: F = J / on_duration.

        For a velocity disturbance this is the kick in m/s instead: the
        simulator reads the same key and applies it once, undivided.
        """
        if self.disturbance == "velocity":
            return self.push_velocity
        return self.impulse / self.on_duration if self.on_duration > 0 else 0.0

    @property
    def magnitude(self) -> float:
        """The swept quantity, in whichever unit this disturbance uses."""
        return self.push_velocity if self.disturbance == "velocity" else self.impulse

    @property
    def magnitude_unit(self) -> str:
        return "m/s" if self.disturbance == "velocity" else "N·s"

    @property
    def force_vector(self) -> Tuple[float, float, float]:
        dx, dy, dz = DIRS[self.direction]
        f = self.force_magnitude
        return (dx * f, dy * f, dz * f)

    @property
    def cell_name(self) -> str:
        """Directory/label name for this cell, e.g. 'fwd_04Ns' or 'noforce'."""
        if not self.enable or self.mode == "off":
            return "noforce"
        if self.mode == "random":
            return "random_disturbance"
        # encode impulse in N·s with 2 digits (0.5 -> 00Ns is bad, so use one
        # decimal when < 10). Keep sortable + human-readable.
        if self.disturbance == "velocity":
            v = self.push_velocity
            return f"{self.direction}_{v:g}mps".replace(".", "p")
        j = self.impulse
        if float(j).is_integer():
            return f"{self.direction}_{int(j):02d}Ns"
        return f"{self.direction}_{j:g}Ns".replace(".", "p")

    # -- config emission ------------------------------------------------
    def _onset_lines(self) -> List[str]:
        """Onset keys: a gait phase and a settling cycle count, never a time."""
        phase = -1.0 if self.onset_phase is None else self.onset_phase
        return [
            f"external_force_onset_phase = {phase}",
            f"external_force_onset_cycle = {self.onset_cycle}",
        ]

    def _simulation_body(self) -> List[str]:
        """The [simulation] key lines shared by both controllers."""
        # Revalidate here as ForceSpec is mutable (inspect.py changes fields
        # after construction).
        self.validate()
        target_lines = [
            f'external_force_body = "{FORCE_BODY}"',
            f'external_force_frame = "{self.frame}"',
        ]
        if not self.enable or self.mode == "off":
            # Emit every identity-bearing field even though no force is applied.
            # This keeps a no-force run off the unrelated simulation.toml
            # defaults, and the simulator still latches an onset while disabled
            # so the control cell is scored over the same window as the cells
            # it is compared against.
            lines = [
                "external_force_enable = false",
                'external_force_mode = "off"',
            ] + target_lines + self._onset_lines() + [
                f"external_force_seed = {self.seed}",
            ]
            # `extra` must be honoured here too. It used to be appended only on
            # the enabled path, so any override attached to a no-force control
            # cell (a robustness condition, a diagnostic) was silently dropped
            # and the cell ran against plain defaults while claiming otherwise.
            for k, v in self.extra.items():
                lines.append(f"{k} = {v}")
            return lines
        lines = [
            "external_force_enable = true",
            f'external_force_mode = "{self.mode}"',
            f'external_force_type = "{self.disturbance}"',
            f'external_push_semantics = "{self.push_semantics}"',
        ] + target_lines
        if self.mode == "fixed":
            fx, fy, fz = self.force_vector
            lines += [f"external_force = [{fx}, {fy}, {fz}]"]
        elif self.mode == "random":
            mx, my, mz = self.force_max
            lines += [f"external_force_max = [{mx}, {my}, {mz}]"]
        if self.mode in ("fixed", "random"):
            # Both modes pulse on this cadence (MdlSimDriver's random branch
            # falls back to legacy continuous reshaking when either is <= 0),
            # so both must always be emitted, not just for "fixed" -- an
            # override that silently doesn't apply is worse than no override.
            lines += [
                f"external_force_on_duration = {self.on_duration}",
                f"external_force_off_duration = {self.off_duration}",
            ]
        lines += self._onset_lines() + [
            f"external_force_seed = {self.seed}",
        ]
        for k, v in self.extra.items():
            lines.append(f"{k} = {v}")
        return lines

    def to_wbic_override(self) -> str:
        """TOML text for `sim.sh -c` — merges over config/robots/sim/simulation.toml.

        The native binary parses this LAST, so these keys win. headless=true so
        the sweep runs without a display.
        """
        lines = ["[simulation]", "headless = true"] + self._simulation_body()
        return "\n".join(lines) + "\n"

    def to_rl_stub(self, base_config: str = RL_BASE_CONFIG) -> str:
        """TOML text for the EnvPool runtime stub loaded via sim_config_path.

        The stub lives beside envpool.toml so all of its relative includes
        resolve. The [simulation] block below overrides only the force keys of
        the included default; everything else stays default.
        """
        lines = [f"%include {base_config}", "", "[simulation]"] + self._simulation_body()
        return "\n".join(lines) + "\n"

    def with_seed(self, seed: int) -> "ForceSpec":
        """Return a copy with a different per-run seed (independent onset draw)."""
        from dataclasses import replace
        return replace(self, seed=seed)


# --- Cell-name parsing ----------------------------------------------------

# The inverse of ForceSpec.cell_name. Both units live here, beside the code
# that writes the names, so a consumer never has to hardcode one of them --
# which is what made the analysis layer blind to velocity sweeps.
CELL_RE = re.compile(
    r"^(?P<dir>fwd|back|left|right|up|down)_(?P<mag>\d+(?:p\d+)?)(?P<unit>Ns|mps)$")

UNIT_LABEL = {"Ns": "N\u00b7s", "mps": "m/s"}
UNIT_AXIS_LABEL = {"Ns": "Impulse magnitude (N\u00b7s)",
                   "mps": "Velocity kick magnitude (m/s)"}


def parse_cell_name(name: str):
    """('fwd_2p5mps') -> ('fwd', 2.5, 'mps'); None if not a push cell."""
    m = CELL_RE.match(name)
    if not m:
        return None
    return (m.group("dir"), float(m.group("mag").replace("p", ".")),
            m.group("unit"))


def cell_name_for(direction: str, magnitude: float, unit: str = "Ns") -> str:
    """Render a cell name in `unit`, matching ForceSpec.cell_name exactly."""
    if unit == "mps":
        return f"{direction}_{magnitude:g}mps".replace(".", "p")
    if float(magnitude).is_integer():
        return f"{direction}_{int(magnitude):02d}Ns"
    return f"{direction}_{magnitude:g}Ns".replace(".", "p")


# --- Constructors ---------------------------------------------------------

def impulse(J: float, direction: str, seed: int = 42,
            onset_phase: "float | None" = None,
            frame: str = DEFAULT_FRAME) -> ForceSpec:
    """A single-pulse impulse of J N·s in `direction` (0.2 s pulse).

    The push lands at a gait phase the simulator draws per episode from the
    cell's seed. Left and right cells of a pair share that seed, so they draw
    the same phase and start from the same pre-push state -- the mirror
    counterfactual holds by construction, with no gait period to measure and
    no half-period shift to apply.
    """
    if direction not in DIRS:
        raise ValueError(f"unknown direction {direction!r}; expected {list(DIRS)}")
    return ForceSpec(enable=True, mode="fixed", direction=direction, frame=frame,
                     impulse=J, seed=seed, onset_phase=onset_phase)


def velocity_kick(v: float, direction: str, seed: int = 42,
                  onset_phase: "float | None" = None,
                  semantics: str = "set",
                  frame: str = DEFAULT_FRAME) -> ForceSpec:
    """A single instantaneous base-velocity kick of `v` m/s in `direction`.

    This is legged_gym's `_push_robots` disturbance promoted to an evaluation
    axis: the simulator overwrites (semantics="set") or superposes
    (semantics="add") the base's world-frame x/y velocity once, at the same
    gait-phase onset the impulse ladder uses. No force is applied, so there is
    no contact impulse and no directly imparted angular velocity.

    Onset, direction, seeding and windowing are shared with `impulse()`; only
    what happens at onset differs.
    """
    if direction not in DIRS:
        raise ValueError(f"unknown direction {direction!r}; expected {list(DIRS)}")
    return ForceSpec(enable=True, mode="fixed", direction=direction, frame=frame,
                     disturbance="velocity", push_velocity=v,
                     push_semantics=semantics, seed=seed, onset_phase=onset_phase)


def noforce(seed: int = 42, frame: str = DEFAULT_FRAME) -> ForceSpec:
    """The no-disturbance baseline cell."""
    return ForceSpec(enable=False, mode="off", seed=seed, frame=frame)
