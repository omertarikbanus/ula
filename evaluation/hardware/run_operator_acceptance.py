#!/usr/bin/env python3
"""End-to-end operator acceptance in the unitree_mujoco loopback.

Unlike ``run_loopback.py`` (scripted auto-transitions), this drives the
*operator path*: a replayed Logitech F710 timeline is published as the one
shared operator snapshot, and the real ``go2robot`` binary must stand, walk,
stop and refuse to move again until it is deliberately re-armed.

What is verified here is software arbitration and bounded response in
simulation.  It is not a hardware-readiness claim: DDS timing, the robot's
own firmware, RF loss and real contact are out of scope.

Usage (inside the dev container, from the repository root):

    python3 evaluation/hardware/run_operator_acceptance.py

Artefacts go to ``data/loopback/<timestamp>_operator/`` (gitignored).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import sim_runtime  # noqa: E402
from operator_snapshot import (  # noqa: E402
    BTN_A, BTN_B, BTN_L2, BTN_R1, OperatorLevels, OperatorSnapshotWriter,
)
import run_loopback  # noqa: E402
from run_loopback import _stop  # noqa: E402

BIN = os.path.join(ROOT, "src", "controller", "bin")
CONTROLLER = os.path.join(ROOT, "src", "controller")
SIM_NAME = "ula_operator_f710"
PROFILE = "unitree_go2_loopback_operator"

RESULTS = {}


def record(stage: str, name: str, passed: bool, detail: str) -> None:
    RESULTS[f"{stage} {name}"] = (passed, detail)
    print(f"[{'PASS' if passed else 'FAIL'}] {stage} {name}: {detail}")


def summary_text() -> str:
    return "\n".join(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}"
                     for name, (ok, detail) in RESULTS.items())


def controller_env() -> dict:
    return {**os.environ,
            "CONFIG_DIR": f"{CONTROLLER}/config/default",
            "VERSION_DIR": f"{CONTROLLER}/config/versions/go2",
            "ROBOT_DIR": f"{CONTROLLER}/config/robots/{PROFILE}"}


class Feeder:
    """Publishes the scripted operator timeline at a fixed rate.

    The feeder never decides anything: it emits levels and a monotonic
    sequence.  Arming, dwell and latching are the controller's.
    """

    def __init__(self, writer: OperatorSnapshotWriter, rate_hz: float = 100.0,
                 walk_s: float = 7.5, walk_vx: float = 0.35,
                 deadman_drop_at: float = -1.0):
        self.writer = writer
        # The walk starts at t=19.5 s. Everything after it (stop chord,
        # re-arm) shifts by the walk's extra length so the phases stay in
        # the same order whatever the distance asked for.
        self.walk_end = 19.5 + walk_s
        self.walk_vx = walk_vx
        self.deadman_drop_at = deadman_drop_at
        self.period = 1.0 / rate_hz
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.sequence = 0
        self.t0 = time.monotonic()

    def levels(self, t: float) -> tuple[int, float, float, float]:
        """Buttons + stick levels for scenario time ``t`` (seconds).

        A press the controller cannot honour yet (the plant has not earned
        the next step) is dropped, not queued, and the clock offset between
        this feeder and the controller varies by a second or two. Each step
        is therefore issued as a short pulse *train*: at least one pulse
        lands after the step is earned, and the surplus pulses are legal
        no-ops -- an arm edge in a state that is not ready for it simply
        does nothing. Sticks stay neutral through every pulse: an advance
        edge with a stick deflected is rejected, not queued.
        """
        buttons = BTN_R1  # the deadman is held whenever a human would drive
        if 0 <= self.deadman_drop_at <= t:
            buttons = 0   # diagnostic run: the operator lets go
        vx = 0.0
        yaw = 0.0
        arm_windows = [
            (3.0, 3.3),    # clear the startup latch, then STAND_UP
            (5.0, 5.3),
            (7.0, 7.3),
            (11.0, 11.3),  # STAND_UP -> BALANCE_STAND once completion fires
            (13.0, 13.3),  # (~5 s ramp + dwell after STAND_UP entry)
            (15.0, 15.3),
            (17.0, 17.3),  # BALANCE_STAND -> LOCOMOTION once settled
            (19.0, 19.3),
        ]
        for t0, t1 in arm_windows:
            if t0 <= t < t1:
                buttons |= BTN_A
                break
        if 19.5 <= t < self.walk_end:    # drive forward while walking
            vx = self.walk_vx
        if self.walk_end <= t < self.walk_end + 2.0:  # stop chord (L2+B)
            buttons |= BTN_L2 | BTN_B
        if self.walk_end + 4.0 <= t < self.walk_end + 4.3:  # re-arm edge
            buttons |= BTN_A
        return buttons, vx, yaw

    def _run(self) -> None:
        while not self.stop.is_set():
            t = time.monotonic() - self.t0
            buttons, vx, _yaw = self.levels(t)
            self.sequence += 1
            self.writer.publish(OperatorLevels(
                session=1, sequence=self.sequence, t=t,
                ly=vx, buttons=buttons))
            time.sleep(self.period)

    def start(self) -> None:
        self.thread.start()

    def shutdown(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2.0)


BASE_RE = (r"PROBE BASE dx=(-?[\d.]+) dy=(-?[\d.]+) "
           r"travel_xy=([\d.]+) z_end=([\d.]+) z_min=([\d.]+)")


def _run_probe(seconds: float) -> dict:
    r = subprocess.run([f"{BIN}/go2probe", "lowstate", str(seconds), "1", "lo"],
                       capture_output=True, text=True, timeout=seconds + 20)
    out = r.stdout + r.stderr
    base = re.search(BASE_RE, out)
    low = re.search(r"PROBE RESULT mode=lowstate pass=(\d)", out)
    return {
        "pass": bool(low and low.group(1) == "1"),
        "travel": float(base.group(3)) if base else float("nan"),
        "z_end": float(base.group(4)) if base else float("nan"),
        "raw": out,
    }


def probe(seconds: float) -> dict:
    """One measurement; retried once when the base pose stream is missing.

    A missing ``PROBE BASE`` line means the simulator published no base pose
    for that window -- an instrumentation gap, not robot motion.  Reporting it
    as a measured distance would blame the robot for a probe problem, so the
    measurement is repeated; if it is still missing the result stays ``nan``
    and the check fails honestly, with the raw output kept for debugging.
    """
    first = _run_probe(seconds)
    if first["travel"] == first["travel"]:  # not NaN: a real measurement
        return first
    second = _run_probe(seconds)
    second["retried"] = True
    if second["travel"] != second["travel"]:
        second["raw"] = first["raw"] + "\n--- retry ---\n" + second["raw"]
    return second


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="store_true",
                        help="keep the artefacts directory path in the output")
    parser.add_argument("--walk-seconds", type=float, default=7.5,
                        help="how long the operator drives forward (default "
                             "7.5 s, the short acceptance run)")
    parser.add_argument("--walk-vx", type=float, default=0.35,
                        help="forward stick level in m/s (default 0.35)")
    parser.add_argument("--min-travel", type=float, default=1.0,
                        help="required base travel in metres (default 1.0)")
    parser.add_argument("--deadman-drop-at", type=float, default=-1.0,
                        help="diagnostic: release the deadman at this feeder "
                             "time; only the deadman check is meaningful")
    args = parser.parse_args()

    feeder_end = 19.5 + args.walk_seconds + 6.0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(ROOT, "data", "loopback", f"{stamp}_operator")
    os.makedirs(out, exist_ok=True)
    print(f"artefacts: {out}")

    sim_exe = sim_runtime.prepare_runtime()
    run_loopback.SIM_EXE = sim_exe  # the harness class reads the module global
    display = sim_runtime.VirtualDisplay()
    display.start()
    sim = run_loopback.Simulator(display.name, os.path.join(out, "sim.log"))
    robot = None
    feeder = None
    writer = OperatorSnapshotWriter(SIM_NAME)
    try:
        sim.start()
        log = open(os.path.join(out, "go2robot.log"), "w")
        # The profile stops the controller at 75 s; a long walk needs the
        # scenario (stop chord, re-arm, probes) to fit, plus margin.
        exit_time = max(75.0, feeder_end + 45.0)
        robot = subprocess.Popen(["stdbuf", "-oL", f"{BIN}/go2robot", "-c",
                                  f"[supervisor]\nexit_time = {exit_time}"],
                                 cwd=BIN,
                                 env=controller_env(), stdout=log,
                                 stderr=subprocess.STDOUT)
        time.sleep(2.0)
        if robot.poll() is not None:
            record("operator", "robot_started", False,
                   f"go2robot exited at startup; see {out}/go2robot.log")
            return 1
        record("operator", "robot_started", True, "go2robot running")

        feeder = Feeder(writer, walk_s=args.walk_seconds, walk_vx=args.walk_vx,
                        deadman_drop_at=args.deadman_drop_at)
        feeder.start()
        time.sleep(1.0)

        # Phase A: stand and walk under operator edges and stick input.
        # 22 s covers the full pulse trains plus several seconds of
        # walking even if every step needed its retry pulse.
        walking = probe(22.0 + (args.walk_seconds - 7.5))
        record("operator", "stands_and_walks",
               walking["pass"] and walking["z_end"] > 0.25
               and walking["travel"] > args.min_travel,
               f"probe pass={walking['pass']} travel={walking['travel']:.2f} m "
               f"z_end={walking['z_end']:.3f} m "
               f"(require > {args.min_travel:g} m)")

        # Phase B: the stop chord must damp the robot.
        time.sleep(6.0)            # scenario reaches the stop window
        stopped = probe(5.0)
        record("operator", "stop_chord_damps",
               stopped["pass"] and stopped["z_end"] < 0.20,
               f"z_end={stopped['z_end']:.3f} m (require < 0.20)")

        # Phase C: after the latch, motion requests must not resume by
        # themselves; the re-arm edge at t=26 only returns to armed passive.
        time.sleep(5.0)
        after = probe(6.0)
        record("operator", "no_resume_after_stop",
               after["pass"] and after["travel"] < 0.30,
               f"travel={after['travel']:.2f} m (require < 0.30)")

        log.flush()
        log_text = open(os.path.join(out, "go2robot.log")).read()
        bad = [ln for ln in log_text.splitlines()
               if re.search(r"reattach|rejected|not available|not enabled", ln)]
        record("operator", "operator_input_accepted", not bad,
               "no transport/config rejection in the log" if not bad
               else f"{len(bad)} rejection line(s), first: {bad[0][:120]}")
        if args.deadman_drop_at >= 0:
            # The arbiter drops to passive first (silent); the safety layer
            # is the backstop. Either way the robot must be damped.
            record("operator", "deadman_release_damps",
                   walking["z_end"] < 0.20,
                   f"z_end={walking['z_end']:.3f} m after the F710 deadman "
                   "was released (require < 0.20)")
        record("operator", "operator_module_loaded",
               "MdlOperatorInput" in log_text,
               "MdlOperatorInput is in the module list of this process")
    finally:
        if feeder is not None:
            feeder.shutdown()
        writer.clear()
        writer.close()
        _stop(robot)
        # Preserve the run's CSV next to the other artefacts: the controller
        # writes it to a single shared path (src/controller/data/current/),
        # so any later run silently overwrites it. An audit must be able to
        # trust that the numbers it reads came from this run.
        src_csv = os.path.join(CONTROLLER, "data", "current", "logs_go2.csv")
        if os.path.isfile(src_csv):
            shutil.copy2(src_csv, os.path.join(out, "logs_go2.csv"))
        sim.stop()
        display.stop()

    summary = summary_text()
    with open(os.path.join(out, "RESULTS.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    if args.keep:
        print(f"kept: {out}")
    return 0 if all(ok for ok, _ in RESULTS.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
