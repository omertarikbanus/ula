"""Demo/replay inputs for the observer GUI.

The observer itself only reads.  This module supplies two non-live inputs:

* ``--write PATH``: append a synthetic operator-status stream (JSONL) at a
  fixed rate.  Used as the mocked live source instead of any robot, DDS,
  shared memory or device.  Every record carries ``"demo": true``.
* ``--probe PATH``: map a loopback ``*_probe.log`` (the harness's exported
  lowstate samples) into observation frames.  Height is measured; velocity is
  derived by differencing.  Foot contact and arbiter/input fields are not in
  the probe log and stay missing.

Neither path writes outside the path given on the command line.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from typing import List, Optional, Sequence

from .records import Frame, PlantView, body_velocity_from_positions

PROBE_LINE = re.compile(
    r"rate=\s*([\d.]+) Hz tick=(\d+) q=\[([-\d. ]+)\] .*?"
    r"pos=\[([-\d. ]+)\]")
PROBE_HEADER = re.compile(r"\[probe\] mode=(\w+) seconds=([\d.]+)")


def scenario(t: float) -> dict:
    """One scripted, obviously synthetic operator-status record."""
    # 0-2 passive, 2-6 stand, 6-10 balance, 10-18 locomotion, 18-21 fault,
    # 21-24 expired input, 24+ recovered balance.
    gait = 10.0 <= t < 18.0
    fault = 18.0 <= t < 21.0
    expired = 21.0 <= t < 24.0
    if t < 2.0:
        state, mode, latch = "PASSIVE", "PASSIVE", "startup"
    elif t < 6.0:
        state, mode, latch = "STAND_UP", "STAND_UP", "none"
    elif t < 10.0 or expired or t >= 24.0:
        state, mode, latch = "BALANCE_STAND", "BALANCE_STAND", "none"
    elif gait:
        state, mode, latch = "LOCOMOTION", "LOCOMOTION", "none"
    else:
        state, mode, latch = "PASSIVE", "PASSIVE", "plant_fault"

    latched = fault
    moving = gait
    cmd_vx = 0.6 * math.sin(0.7 * (t - 10.0)) if moving else 0.0
    body_vx = cmd_vx * 0.94 + 0.01 * math.sin(11.0 * t)
    height = 0.30 if moving else (0.28 if state != "PASSIVE" else 0.117)
    if fault:
        height = 0.12
    phase = (t * 2.2) % 1.0
    contacts = ([1.0 if phase < 0.5 else 0.0,
                 0.0 if phase < 0.5 else 1.0,
                 0.0 if phase < 0.5 else 1.0,
                 1.0 if phase < 0.5 else 0.0]
                if moving else [0.5, 0.5, 0.5, 0.5])
    tau = [0.0] * 12
    if moving:
        tau = [4.0 * math.sin(6.0 * t + i * 0.7) for i in range(12)]
    elif state != "PASSIVE":
        tau = [0.4 * math.sin(1.3 * t + i) for i in range(12)]
    if fault:
        tau = [0.0] * 12

    age = 0.30 + 0.02 * math.sin(3.0 * t) if expired else 0.01
    fresh = not expired and t >= 1.0
    return {
        "t": round(t, 4),
        "demo": True,
        "session": 7,
        "supervisor_state": state,
        "control_mode": mode,
        "controller": ("MPC + WBIC" if moving else None),
        "operator": {
            "present": t >= 1.0,
            "reader_alive": t >= 1.0,
            "fresh": fresh,
            "session": 7,
            "sequence": int(t * 50.0) + 1,
            "sample_age_s": round(age, 4),
            "levels_valid": fresh,
            "new_frame": True,
            "buttons": 0x100 if moving else 0,
            "sticks": [round(cmd_vx / 0.8, 3), 0.0, 0.0, 0.0],
            "triggers": [0.0, 0.0],
        },
        "arbiter": {
            "enabled": True,
            "mode": mode,
            "latched": latched,
            "latch": latch,
            "owner": "operator_arbiter",
            "armed": not latched,
            "input_accepted": fresh,
            "plant_healthy": not fault,
            "request_rejected": False,
        },
        "plant": {
            "healthy": not fault,
            "driver_fresh": not fault,
            "estop_flags": 0x8 if fault else 0,
            "height": round(height + 0.004 * math.sin(9.0 * t), 4),
            "roll": round(0.02 * math.sin(5.0 * t), 4),
            "pitch": round(0.03 * math.sin(3.0 * t), 4),
            "state_age_us": 320.0 if not fault else 25000.0,
            "lowcmd_hz": 487.0 if not fault else 0.0,
            "max_gap_ms": 4.2 if not fault else 250.0,
            "overrun_count": 2,
        },
        "command": [round(cmd_vx, 3), 0.0, 0.0],
        "body": [round(body_vx, 3), 0.0, round(0.01 * math.sin(7.0 * t), 3)],
        "contacts": contacts,
        "motor": {"tau": [round(v, 3) for v in tau],
                  "tau_source": "demo"},
    }


def write_stream(path: str, seconds: float, rate: float) -> int:
    """Append a growing status stream; the GUI tails it as a live mock."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    steps = max(1, int(seconds * rate))
    with open(path, "a") as f:
        for i in range(steps):
            t = i / rate
            f.write(json.dumps(scenario(t), separators=(",", ":")) + "\n")
            f.flush()
            time.sleep(1.0 / rate)
    return steps


def load_probe(path: str) -> List[Frame]:
    """Read loopback lowstate samples into demo frames (height only)."""
    frames: List[Frame] = []
    positions: List[Sequence[float]] = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            match = PROBE_LINE.search(line)
            if not match:
                continue
            rate = float(match.group(1))
            tick = int(match.group(2))
            pos = [float(v) for v in match.group(4).split()]
            if len(pos) != 3 or rate <= 0.0:
                continue
            t = tick / rate
            if frames and t <= frames[-1].t:
                continue
            positions.append(pos)
            frames.append(Frame(
                t=t,
                supervisor_state=None,
                control_mode=None,
                controller=None,
                plant=PlantView(height=pos[2]),
                demo=True,
                missing=frozenset({
                    "supervisor_state", "control_mode", "contact",
                    "command_velocity", "arbiter", "input_session",
                    "input_sequence", "estop_flags", "motor_tau"}),
            ))
    if len(frames) >= 2:
        times = [fr.t for fr in frames]
        velocities = body_velocity_from_positions(positions, times)
        frames = [Frame(**{**fr.__dict__, "body_vel": vel})
                  for fr, vel in zip(frames, velocities)]
    return frames


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", metavar="PATH",
                       help="append a synthetic live-status stream (demo)")
    group.add_argument("--probe", metavar="LOG",
                       help="inspect a loopback probe log")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--rate", type=float, default=20.0)
    args = parser.parse_args(argv)
    if args.write:
        count = write_stream(args.write, args.seconds, args.rate)
        print(f"wrote {count} demo records to {args.write}")
        return 0
    frames = load_probe(args.probe)
    print(f"{len(frames)} probe samples, t="
          f"{frames[0].t:.2f}..{frames[-1].t:.2f} s" if frames
          else "no probe samples found")
    return 0 if frames else 1


if __name__ == "__main__":
    sys.exit(main())
