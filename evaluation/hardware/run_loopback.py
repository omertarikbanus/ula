#!/usr/bin/env python3
"""Loopback stage runner for the Go2 testing pipeline.

Drives the unitree_mujoco simulator and the go2 executables through the
stages described in docs/go2.md, saving logs, pass/fail results and
screenshots under data/loopback/<timestamp>/.

Stages:
  1    topic smoke (go2probe lowstate against a fresh simulator)
  2    sign + saturation probes (go2bench probe-signs, probe-sat)
  3    low-level stand (go2bench stand)
  4    MIT-mode gait (go2robot auto-transition chain)
  5    RL-mode rollout (go2robot with the exported policy)
  6    fault injection (kill the simulator under go2bench damping; the
       driver must latch estop and keep publishing CRC-correct damping)
  7    safety-gate fault injection (four runs: roll limit, deadman with
       no remote, height limit, a simulator that freezes for 0.5 s -- each
       must warn, latch its estop bit and keep the robot damped)
  all  all of the above in order

The simulator is third-party/unitree_mujoco, built with Bazel
(@unitree_mujoco//:unitree_mujoco) and run from a runtime directory under
data/loopback/sim/ prepared by sim_runtime.py. It renders to a private Xvfb
display unless --display names an existing one. Each stage runs in its own
try block: a harness error fails that stage, kills its processes, and the
remaining stages and the results file are still produced.

Run it in the dev container: `make loopback`.
"""

import argparse
import csv
import os
import re
import signal
import subprocess
import sys
import time

import sim_runtime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONTROLLER = os.path.join(ROOT, "src", "controller")
BIN = os.path.join(CONTROLLER, "bin")
SIM_EXE = None  # runtime copy of the simulator, set in main()

RESULTS = {}
RESULTS_PATH = None


def _write_results():
    with open(RESULTS_PATH, "w") as f:
        f.write(_summary() + "\n")


def record(stage, name, passed, detail):
    """Record one check; the results file is rewritten after every check so
    a later harness crash cannot lose the evidence from earlier stages."""
    RESULTS[f"{stage} {name}"] = (passed, detail)
    _write_results()
    print(f"[{_tag(detail, passed)}] {stage} {name}: {detail}")


def _tag(detail, passed):
    if "(report only)" in detail:
        return "INFO"
    return "PASS" if passed else "FAIL"


def _summary():
    return "\n".join(f"{_tag(d, ok)}  {n}: {d}"
                     for n, (ok, d) in RESULTS.items())


def sh(argv, timeout=None):
    return subprocess.run(argv, timeout=timeout,
                          capture_output=True, text=True)


def _stop(proc, timeout=10):
    """Terminate a child and reap it (a killed child that is never waited
    for stays a zombie)."""
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout)


def _wait(proc, timeout):
    """Wait for a child, killing it if it overruns (see _stop)."""
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _stop(proc)


class Simulator:
    """One unitree_mujoco instance per stage on a fixed X display."""

    def __init__(self, display, log_path):
        self.display = display
        self.log_path = log_path
        self.proc = None
        self.log = None

    def start(self):
        env = dict(os.environ, DISPLAY=self.display)
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen([SIM_EXE], env=env, stdout=self.log,
                                     stderr=subprocess.STDOUT)
        time.sleep(3.0)  # DDS discovery + startup-pose settle
        if self.proc.poll() is not None:
            raise RuntimeError("simulator exited at startup; see "
                               + self.log_path)

    def screenshot(self, path):
        # Grab the viewer's 3D viewport directly from Xvfb. Capture failure
        # does not invalidate control checks, but must not pass silently.
        try:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
                 "-f", "x11grab", "-video_size", "314x682",
                 "-i", f"{self.display}+270,0", "-frames:v", "1",
                 "-threads", "1", "-update", "1", path],
                timeout=10, check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[WARN] could not capture {path}: {exc}")

    def stop(self):
        _stop(self.proc)
        self.proc = None
        if self.log:
            self.log.close()
            self.log = None


def _close_all(*files):
    for f in files:
        if f:
            f.close()


def _controller_env():
    return {**os.environ,
            "CONFIG_DIR": f"{CONTROLLER}/config/default",
            "VERSION_DIR": f"{CONTROLLER}/config/versions/go2",
            "ROBOT_DIR": f"{CONTROLLER}/config/robots/unitree_go2_loopback"}


def stage1(out, display):
    sim = Simulator(display, os.path.join(out, "stage1_sim.log"))
    try:
        sim.start()
        r = sh([f"{BIN}/go2probe", "lowstate", "5", "1", "lo"],
               timeout=30)
        open(os.path.join(out, "stage1_probe.log"), "w").write(
            r.stdout + r.stderr)
        m = re.search(r"PROBE RESULT .*pass=(\d).*rate_hz=([\d.]+)", r.stdout)
        # The probe's result line is the verdict: the process itself has a
        # known CycloneDDS exit race (nonzero exit after printing a good
        # result), so the exit code is recorded for diagnosis but only a
        # missing result line fails the stage.
        record("stage1", "topic_smoke", bool(m and m.group(1) == "1"),
               (m.group(0) if m else "no result line")
               + f" (probe exit={r.returncode})")
    finally:
        sim.stop()


def bench_stage(out, display, name, mode, duration, shots=()):
    sim = Simulator(display, os.path.join(out, f"{name}_sim.log"))
    logf = None
    p = None
    try:
        sim.start()
        logf = open(os.path.join(out, f"{name}.log"), "w")
        p = subprocess.Popen(
            [f"{BIN}/go2bench", mode, str(duration)],
            stdout=logf, stderr=subprocess.STDOUT,
            cwd=BIN, env=_controller_env())
        for t, shot in shots:
            time.sleep(t)
            sim.screenshot(os.path.join(out, shot))
        _wait(p, duration + 60)
        _close_all(logf)
        logf = None
        log = open(os.path.join(out, f"{name}.log")).read()
        m = re.search(r"BENCH RESULT .*", log)
        record(name, mode, bool(m and "pass=1" in m.group(0)),
               m.group(0) if m else "no result line")
    finally:
        _stop(p)
        _close_all(logf)
        sim.stop()


def robot_stage(out, display, name, extra_config, duration, shots=(),
                min_dx=None):
    sim = Simulator(display, os.path.join(out, f"{name}_sim.log"))
    logf = probef = None
    p = probe = None
    try:
        sim.start()
        env = _controller_env()
        # Upright evidence runs concurrently with the controller (the probe
        # samples rt/lowstate while the robot is being controlled).
        probef = open(os.path.join(out, f"{name}_probe.log"), "w")
        probe = subprocess.Popen(
            ["stdbuf", "-oL", f"{BIN}/go2probe", "lowstate",
             str(duration), "1", "lo"],
            stdout=probef, stderr=subprocess.STDOUT,
            env=os.environ)
        argv = [f"{BIN}/go2robot"]
        if extra_config:
            argv += ["-c", extra_config]
        logf = open(os.path.join(out, f"{name}.log"), "w")
        p = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT,
                             env=env, cwd=BIN)
        started = time.time()
        for t, shot in shots:
            time.sleep(t)
            sim.screenshot(os.path.join(out, shot))
        _wait(p, duration + 60)
        ran_s = time.time() - started
        _wait(probe, 30)
        _close_all(logf, probef)
        logf = probef = None
        log = open(os.path.join(out, f"{name}.log")).read()
        # fatalError() exits with status 0, so check the run time and the
        # log, not only the exit code.
        record(name, "controller_ran",
               p.returncode == 0 and ran_s > 0.8 * duration - 5
               and "[EE]" not in log
               and "Unable to find robot element" not in log,
               f"ran {ran_s:.1f}s, exit={p.returncode}, "
               f"errors={log.count('[EE]')}")
        armed = "fall detection armed" in log
        fall = "fall detected" in log
        record(name, "fall_detection", armed and not fall,
               f"armed={armed}, fall detected={fall}")
        text = open(os.path.join(out, f"{name}_probe.log")).read()
        # Upright = level AND above 0.17 m (collapsed: 0.11-0.12 m; the RL
        # gait walks at ~0.20 m): a collapsed Go2 also lies level (|w|~1),
        # so orientation alone is not evidence of standing. Only samples
        # taken while the controller ran count: the probe outlives it and
        # its post-exit samples are the (expected) damped collapse.
        samples = re.findall(r"q=\[([-0-9.]+) [^\]]*\].*pos=\[[-0-9.]+ "
                             r"[-0-9.]+ ([-0-9.]+)\]", text)
        in_run = samples[:max(1, int(ran_s) + 1)]
        upright = sum(1 for w, z in in_run
                      if abs(float(w)) > 0.95 and float(z) > 0.17)
        record(name, "upright_fraction",
               bool(in_run) and upright >= 0.6 * len(in_run),
               f"{upright}/{len(in_run)} samples |w|>0.95 and z>0.17 m "
               f"(controller window {ran_s:.0f}s)")
        base = re.search(r"PROBE BASE dx=([-\d.]+) dy=([-\d.]+) "
                         r"travel_xy=([-\d.]+) z_end=([-\d.]+) "
                         r"z_min=([-\d.]+)", text)
        if base:
            dx = float(base.group(1))
            # z_end is not a criterion: the probe outlives the controller,
            # so its last samples are taken after the exit-time collapse.
            ok = min_dx is None or dx >= min_dx
            record(name, "base_travel", ok, base.group(0)[len("PROBE BASE "):]
                   + (f" (require dx>={min_dx})" if min_dx is not None
                      else " (report only)"))
        else:
            record(name, "base_travel", False, "no PROBE BASE line")
    finally:
        _stop(p)
        _stop(probe)
        _close_all(logf, probef)
        sim.stop()


BENCH_ESTOP_RE = re.compile(
    r"\[bench damping\] t=\s*([\d.]+)s .*estop=(0x[0-9a-f]+)")


def bench_samples(path):
    """(t, estop) samples from a go2bench damping log; [] while the file
    does not exist yet (the kill synchronization polls a growing log)."""
    try:
        text = open(path).read()
    except FileNotFoundError:
        return []
    return [(float(t), e) for t, e in BENCH_ESTOP_RE.findall(text)]


def stage6(out, display):
    """Kill the plant under a running driver: estop must latch and the
    damping stream must continue, CRC-correct, without the plant."""
    sim = Simulator(display, os.path.join(out, "stage6_sim.log"))
    spyf = benchf = None
    spy = p = None
    bench_path = os.path.join(out, "stage6_bench.log")
    try:
        sim.start()
        env = _controller_env()
        spyf = open(os.path.join(out, "stage6_spy.log"), "w")
        spy = subprocess.Popen(
            [f"{BIN}/go2probe", "lowcmd", "14", "1", "lo"],
            stdout=spyf, stderr=subprocess.STDOUT,
            env=os.environ)
        benchf = open(bench_path, "w")
        # stdbuf -oL: the kill synchronization below polls this log while
        # the bench runs, and printf to a file is block-buffered by default
        # (samples would only reach disk at exit).
        p = subprocess.Popen(["stdbuf", "-oL", f"{BIN}/go2bench",
                              "damping", "12"],
                             stdout=benchf, stderr=subprocess.STDOUT,
                             env=env)
        # Synchronize on the bench's own clock instead of a fixed sleep:
        # wait until it has published at least two healthy samples, then
        # kill the plant at a known bench-relative time. DDS discovery
        # delay can shift everything; classifying by wall time would race.
        t_kill = None
        deadline = time.time() + 10
        while time.time() < deadline:
            good = [(t, e) for t, e in bench_samples(bench_path)
                    if e == "0x0"]
            if len(good) >= 2:
                t_kill = good[-1][0]
                break
            time.sleep(0.2)
        if t_kill is None:
            raise RuntimeError("bench produced no healthy samples; "
                               "see " + bench_path)
        sim.stop()  # plant disappears mid-run
        _wait(p, 60)
        _wait(spy, 30)
        _close_all(benchf, spyf)
        benchf = spyf = None
        spylog = open(os.path.join(out, "stage6_spy.log")).read()
        # Before/after are defined by the kill instant on the bench's own
        # clock (t_kill = last healthy sample's stamp; the kill happens
        # right after it). The +1.9 s margin skips the sample that may
        # have been written between the last poll and the kill; the estop
        # latches within the 20 ms state timeout, so the next samples must
        # show it.
        lines = bench_samples(bench_path)
        before = [e for t, e in lines if t <= t_kill]
        after = [e for t, e in lines if t >= t_kill + 1.9]
        latched = (bool(before) and all(e == "0x0" for e in before)
                   and bool(after) and all(e != "0x0" for e in after))
        m = re.search(r"PROBE RESULT mode=lowcmd frames=(\d+) rate_hz=([\d.]+) "
                      r"crc_ok=(\d+) crc_bad=(\d+) damping=(\d+)", spylog)
        # Stream continuity, not just CRC: the rate must sit in a plausible
        # band and the frame count must be consistent with the spy window
        # (the damping stream has to keep flowing for the whole bench run,
        # after the plant is gone).
        if m:
            frames, rate = int(m.group(1)), float(m.group(2))
            stream_ok = (m.group(4) == "0" and frames > 0
                         and m.group(1) == m.group(5)
                         and 100.0 <= rate <= 1000.0
                         and frames >= 0.5 * rate * 14.0)
        else:
            stream_ok = False
        record("stage6", "estop_latch", latched,
               f"estop before kill={sorted(set(before))} "
               f"after={sorted(set(after))} (kill at bench t={t_kill:.1f}s)")
        record("stage6", "damping_stream", stream_ok,
               m.group(0) if m else "no spy result")
    finally:
        _stop(p)
        _stop(spy)
        _close_all(benchf, spyf)
        sim.stop()


def fault_stage(out, display, name, extra_config, expect_warning,
                expect_bit, freeze_at=None):
    """Fault injection (audit B3/B5): run the controller with a sabotaged
    safety limit, an unmet deadman, or a simulator that freezes for 0.5 s
    after freeze_at seconds; the gate must warn, latch its estop bit, and
    keep the robot damped inside the controller window."""
    sim = Simulator(display, os.path.join(out, f"{name}_sim.log"))
    logf = probef = None
    p = probe = None
    exit_s = 20
    try:
        sim.start()
        env = _controller_env()
        # Logging is on so the estop latch is observable in the CSV; the
        # harness also removes any stale file first (a very early fatal
        # could exit before the supervisor's own unlink runs).
        csv_path = os.path.join(CONTROLLER, "data", "current", "logs_go2.csv")
        if os.path.exists(csv_path):
            os.remove(csv_path)
        extra = (extra_config +
                 f"\n[supervisor]\nexit_time = {exit_s}"
                 "\n[supervisor.log]\nenable = true")
        probef = open(os.path.join(out, f"{name}_probe.log"), "w")
        probe = subprocess.Popen(
            ["stdbuf", "-oL", f"{BIN}/go2probe", "lowstate",
             str(exit_s + 4), "1", "lo"],
            stdout=probef, stderr=subprocess.STDOUT,
            env=os.environ)
        logf = open(os.path.join(out, f"{name}.log"), "w")
        p = subprocess.Popen([f"{BIN}/go2robot", "-c", extra],
                             stdout=logf, stderr=subprocess.STDOUT,
                             env=env, cwd=BIN)
        if freeze_at is not None:
            time.sleep(freeze_at)
            sim.proc.send_signal(signal.SIGSTOP)
            time.sleep(0.5)
            sim.proc.send_signal(signal.SIGCONT)
        _wait(p, exit_s + 60)
        _wait(probe, 30)
        _close_all(logf, probef)
        logf = probef = None
        log = open(os.path.join(out, f"{name}.log")).read()
        hit = expect_warning in log
        record(name, "safety_warning", hit,
               f"'{expect_warning}' present" if hit
               else f"no '{expect_warning}' in the controller log")

        # Latch evidence in the controller's own estop_flags stream: the
        # rows after the LAST clean (0) row must all carry the expected bit.
        # Everything before that is the bring-up window, where the staleness
        # bit legitimately blinks on and off.
        ages_us = []
        try:
            with open(csv_path) as f:
                rows = list(csv.reader(f))
            flags_col = rows[0].index("MdlUnitreeDriver_estop_flags")
            rows = [r for r in rows if len(r) == len(rows[0])]
            flags = [int(float(r[flags_col])) for r in rows[1:]]
            age_col = rows[0].index("MdlUnitreeDriver_state_age_us")
            ages_us = [float(r[age_col]) for r in rows[1:]]
            last_zero = max((i for i, f in enumerate(flags) if f == 0),
                            default=-1)
            tail = flags[last_zero + 1:]
            latched = (len(tail) >= 100
                       and all(f & expect_bit for f in tail))
            detail = (f"{len(tail)} trailing samples after the last clean "
                      f"row, all with bit 0x{expect_bit:x}"
                      if latched else
                      f"tail={len(tail)} samples, "
                      f"flags seen {sorted(set(flags))[-4:]}, "
                      f"expected bit 0x{expect_bit:x}")
        except (OSError, ValueError, IndexError) as e:
            latched, detail = False, f"no controller log stream: {e}"
        record(name, "estop_latched", latched, detail)

        # Outcome: the robot must be down INSIDE the controller window.
        # (z_end is meaningless -- the probe outlives the controller and
        # every run ends in the exit collapse; see robot_stage.) The
        # injections fire by ~10 s (auto-chain timing), the controller runs
        # to exit_s = 20 s.
        text = open(os.path.join(out, f"{name}_probe.log")).read()
        samples = re.findall(r"q=\[([-0-9.]+) [^\]]*\].*pos=\[[-0-9.]+ "
                             r"[-0-9.]+ ([-0-9.]+)\]", text)
        window = [float(z) for i, (w, z) in enumerate(samples)
                  if 12 <= i <= 18]
        down = bool(window) and min(window) < 0.20
        record(name, "damped_in_window", down,
               f"min z {min(window):.3f} m in t=12..18 s"
               if window else "no probe samples in the window")

        if freeze_at is not None:
            # The state stream is back, and the robot stays down with it.
            age_ms = max(ages_us[-1000:], default=float("inf")) / 1000
            z = max(window[-4:], default=1.0)
            record(name, "no_restart", age_ms < 20 and z < 0.20,
                   f"in the last 2 s the state is at most {age_ms:.1f} ms "
                   f"old; max z {z:.3f} m in t=15..18 s")
    finally:
        _stop(p)
        _stop(probe)
        _close_all(logf, probef)
        sim.stop()


def run_stages(stages, out, display):
    for s in stages:
        try:
            if s == "1":
                stage1(out, display)
            elif s == "2":
                bench_stage(out, display, "stage2_signs", "probe-signs",
                            30, shots=[(4, "stage2_signs.png")])
                bench_stage(out, display, "stage2_sat", "probe-sat", 30)
            elif s == "3":
                bench_stage(out, display, "stage3", "stand", 14,
                            shots=[(5, "stage3_mid.png"),
                                   (5, "stage3_hold.png")])  # cumulative
            elif s == "4":
                robot_stage(out, display, "stage4", "", 32,
                            shots=[(4, "stage4_standup.png"),
                                   (5, "stage4_balance.png"),
                                   (6, "stage4_trot_a.png"),
                                   (6, "stage4_trot_b.png"),
                                   (8, "stage4_trot_c.png")])
            elif s == "5":
                robot_stage(out, display, "stage5",
                            "[control_parameters]\ncontrol_mode = 5\n"
                            "[supervisor]\nauto_transitions = false\n"
                            "exit_time = 25", 30,
                            shots=[(4, "stage5_hold.png"),
                                   (6, "stage5_policy_a.png"),
                                   (6, "stage5_policy_b.png"),
                                   (6, "stage5_policy_c.png")],
                            min_dx=1.0)
            elif s == "6":
                stage6(out, display)
            elif s == "7":
                # Roll path: a tiny roll limit arms normally (the arming
                # hysteresis uses its own thresholds) and then trips.
                fault_stage(out, display, "stage7",
                            "[go2_safety]\nfall_roll = 0.001",
                            "fall detected", 0x8)
                # Deadman path: no remote exists in loopback, so the first
                # non-passive mode must trip the deadman.
                fault_stage(out, display, "stage7_deadman",
                            "[go2_safety]\ndeadman_required = true",
                            "deadman violated", 0x2)
                # Height path: a height limit above the standing pose trips
                # the fall gate through the height criterion.
                fault_stage(out, display, "stage7_height",
                            "[go2_safety]\nfall_height = 0.5",
                            "fall detected", 0x8)
                # The trot starts at 10 s. The robot must stay damped when
                # the state stream comes back.
                fault_stage(out, display, "stage7_frozen", "",
                            "re-subscribed", 0x1, freeze_at=12)
        except Exception as e:  # noqa: BLE001 - a harness error must not
            # eat the results of the other stages; fail this one and run on.
            record(f"stage{s}", "harness_error", False, f"{type(e).__name__}: "
                                                          f"{e}")


def main():
    global RESULTS_PATH, SIM_EXE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["1", "2", "3", "4", "5", "6", "7", "all"])
    parser.add_argument("--display",
                        help="existing X display (default: a private Xvfb)")
    args = parser.parse_args()

    out = os.path.join(ROOT, "data", "loopback",
                       time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    RESULTS_PATH = os.path.join(out, "RESULTS.txt")
    print(f"artifacts: {out}")
    SIM_EXE = sim_runtime.prepare_runtime()
    xvfb = sim_runtime.VirtualDisplay()
    if args.display is None:
        xvfb.start()
        args.display = xvfb.name

    stages = (["1", "2", "3", "4", "5", "6", "7"] if args.stage == "all"
              else [args.stage])
    try:
        run_stages(stages, out, args.display)
    finally:
        xvfb.stop()
    _write_results()
    print("\n" + _summary())
    if not RESULTS:
        print("no stages produced results", file=sys.stderr)
        return 1
    return 0 if all(ok for ok, _ in RESULTS.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
