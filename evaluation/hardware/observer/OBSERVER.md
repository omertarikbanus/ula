# Go2 simulator observer (read-only GUI)

A local, read-only observation and replay GUI for the Go2 MuJoCo loopback.
It displays **exported status/telemetry records only**: the controller CSV log
and, optionally, an operator-status JSONL stream. It has no DDS, device,
network, shared-memory or command path, and it sends nothing to a robot.

> **SIMULATION ONLY.** The default source is the controller log of the
> Unitree MuJoCo loopback (`unitree_go2_loopback`, DDS domain 1 on `lo`).
> This tool is not evidence of physical readiness and must not be used to
> authorize hardware motion.

## Run

Inside the dev container (`make docker-exec`), from `/app`:

```bash
# Follow the controller's live CSV log (Unitree MuJoCo loopback default).
python -m evaluation.hardware.observer

# Explicit path, or a completed log (the header shows STALE when the file
# stops advancing; a missing file shows UNAVAILABLE with the OS error).
python -m evaluation.hardware.observer --csv src/controller/data/current/logs_go2.csv

# Optional operator-status JSONL stream (input session/sequence, owner).
python -m evaluation.hardware.observer --status /tmp/observer/status.jsonl

# Demo scenario in memory: clearly labelled DEMO, not telemetry.
python -m evaluation.hardware.observer --demo

# Replay the harness's lowstate probe log (height; velocity is derived).
python -m evaluation.hardware.observer --probe data/loopback/<run>/stage5_probe.log

# Automated capture: exit after N seconds.
python -m evaluation.hardware.observer --demo --duration 10
```

Keys: `1`-`5` filter by supervisor state, `a` all, `f` faults only,
`[` / `]` history window, `space` pause, `q` quit. Filter chips are clickable.

To look at it from the host, forward an X display into the container, e.g.
`ssh -X` or `docker run -e DISPLAY` with an X socket; otherwise run the
private-Xvfb capture below and read the PNG.

### Display dependency

The image has **no `tkinter`** (`python3-tk` is not installed and this tool
does not install packages), so the GUI uses the container's existing libX11
through the Python standard library `ctypes` (`observer/x11.py`). It needs an
X display; inside the container, Xvfb is already installed and used by the
loopback.

```bash
# Headless visual check (same ffmpeg x11grab method as run_loopback.py).
Xvfb :99 -screen 0 1280x800x24 -nolisten tcp &
DISPLAY=:99 python -m evaluation.hardware.observer --demo --duration 30 &
sleep 3
DISPLAY=:99 ffmpeg -nostdin -y -loglevel error -f x11grab \
  -video_size 1280x800 -i :99+0,0 -frames:v 1 -update 1 /tmp/observer.png
```

## What is shown

| Panel | Evidence |
|---|---|
| Observed control | `supervisor_state` / `supervisor_control_mode`; MPC+WBIC vs residual RL is named only from `RL_LOCOMOTION`, never from policy-column presence |
| Operator arbiter | `supervisor_operator_*` (enabled, mode, latch, armed, plant-health); owner only if a status record exports it |
| Operator input | `MdlOperatorInput_*` presence/valid/age/buttons and the last new frames; session/sequence when the source exports them |
| Plant/driver | driver state age, lowcmd rate, estop flags with decoded bits, height/roll/pitch |
| Motor output | `MdlUnitreeDriver_wire_tau` (fallback: `MdlLegController_tau_cmd`), estop-derived fault names |
| Velocity | `MdlWBIC_wbc_body_vel_cmd` vs `MdlStateEstimator_vBody`; command dashed |
| Height/contact | `MdlStateEstimator_p[2]`, four `MdlStateEstimator_contact` strips (0 = lifted, 0.5 = stance/trust; in PASSIVE 0.5 is the estimator default) |

A field the build does not export is shown as missing ("not exported"), never
as zero, false, "healthy" or green. A missing/unreadable file is a red
`UNAVAILABLE` banner with the OS error; a parsed but idle file is `STALE`
(amber). `LIVE` is green only while the file is advancing.

## Status JSONL contract (optional)

One object per line; unknown keys are ignored and missing keys stay missing:

```json
{"t": 12.5, "demo": false,
 "supervisor_state": "LOCOMOTION", "control_mode": "LOCOMOTION",
 "operator": {"present": true, "reader_alive": true, "fresh": true,
              "session": 7, "sequence": 421, "sample_age_s": 0.012,
              "buttons": 256, "new_frame": true,
              "sticks": [0.4, 0.0, 0.0, -0.1], "triggers": [0.0, 0.0]},
 "arbiter": {"enabled": true, "mode": "LOCOMOTION", "latched": false,
             "latch": "none", "owner": "operator_arbiter", "armed": true,
             "input_accepted": true, "plant_healthy": true},
 "plant": {"healthy": true, "driver_fresh": true, "estop_flags": 0,
           "height": 0.281, "roll": 0.01, "pitch": -0.02},
 "command": [0.5, 0.0, 0.0], "body": [0.48, 0.01, 0.0],
 "contacts": [1, 1, 0, 0],
 "motor": {"tau": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}}
```

`"demo": true` (or a `--demo/--probe` source) produces the DEMO badge; demo
data is never presented as robot evidence. A synthetic live stream can be
generated with `python -m evaluation.hardware.observer.demo --write PATH`
(this is the mocked live source used for the visual check; the GUI itself
only reads).

## Scope

New files: `evaluation/hardware/observer/` and
`evaluation/tests/test_observer_records.py`. No controller, driver, config,
shared-memory or hardware file is modified or written. Tests cover the pure
record mapping, freshness, filters and the read-only source behavior:

```bash
python -m pytest -q evaluation/tests/test_observer_records.py
```
