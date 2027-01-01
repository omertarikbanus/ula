# Go2 robot

Run the controller through the Unitree Go2's own interface: first against a simulated Go2, then,
gate by gate, on the real robot. So far only the simulated part has been done. In "loopback" the
robot program talks to a simulator that stands in for the Go2 on the network.

From the repository root, with the dev container running:

```bash
make loopback
```

Expect stage results in `data/loopback/<timestamp>/RESULTS.txt`. Stage 5 needs the
exported model described below.

**Loopback checks integration. They do not authorize physical motion.** Real motion
must follow the gates below, with a trained operator at the Unitree remote and a way
to support the robot. Do not select locomotion as the initial mode or enable automatic
transitions on hardware.

## Which command talks to what

`make go2` puts the programs into `src/controller/bin`; run them from that directory.

| Command | What it does | Talks to |
|---|---|---|
| `./go2_sim.sh` | Full controller | Simulated Go2 (`unitree_mujoco`, DDS domain 1 on `lo`) |
| `./go2bench_sim.sh <mode>` | Single joints or a stand: `damping`, `probe-signs`, `probe-sat`, `stand` | Simulated Go2 |
| **`./go2.sh`** | Full controller | **The real robot** (DDS domain 0) |
| **`./go2bench.sh <mode>`** | As above | **The real robot** |
| `./go2probe lowstate [seconds] [domain] [interface]` | Only listens to the robot's state | Either one; default 5 s, domain 1, `lo` |

The two real-robot commands use `src/controller/config/robots/unitree_go2/overrides.toml`; set
`network_interface` there to the network card that faces the robot. They release the robot's own motion
service before they send commands. The simulated Go2 has no such service.

## Driver and joint convention

`MdlUnitreeDriver` subscribes to `rt/lowstate`, timestamps/decodes joint, IMU and remote
data, then publishes `rt/lowcmd` at the 500 Hz module rate. `Go2ClockHW`, `Go2MotorHW`
and `Go2IMUHW` expose it to the shared controller. The DDS callback copies readings;
it does not run the control algorithm. IMU quaternion is w,x,y,z, gyro is body-frame,
and accelerometer readings include gravity as proper acceleration. Validate real frame
and latency assumptions at the bench. The launch scripts select the config relative
to `src/controller/bin`; they do not change into it.

| Axes / motor indices (identity) | Leg | Joint signs (abad, thigh, calf) |
|---|---|---|
| 0–2 | FR | +, −, − |
| 3–5 | FL | +, −, − |
| 6–8 | RR | +, −, − |
| 9–11 | RL | +, −, − |

Wire position = sign × controller position + offset; velocity and torque use sign
only. Default offsets are zero, gains unchanged. Wire limits (rad) are ±1.0472 on
abduction, [−1.5708, 3.4907] on front thigh, [−0.5236, 4.5379] on rear thigh, and
[−2.7227, −0.83776] on calf, with 0.05 rad inward margin. CRC covers the initialized
frame (including unused slots); disabled loops use Unitree sentinels. The driver
bounds reconstructed total torque (PD plus feedforward) using the most recent state.
Wire friction feedforward defaults to 0.2 N·m Coulomb and 0.1 N·m/(rad/s) viscous; those
match the loopback model's values, not a measurement of the real actuators.

## Safety and operator control

| Layer | What it does |
|---|---|
| Driver | Damping at startup, for disabled axes and for nonfinite or all-zero commands; wire position and torque clamps. Fresh→stale LowState (20 ms), Unitree L2+B, or persistent overrun latch a stop; startup without any state may clear when data first arrives. |
| Independent monitor | At a 20 ms gap after the loop is armed, latch overrun and stream damping about every 2 ms. The in-loop watchdog also checks >10 successive gaps beyond 1.5× the controller period. A slow loop can still miss the 500 Hz target without tripping. |
| `MdlGo2Safety` | In a non-passive mode, requires fresh R1 (physical profile) and a finite estimate. Once a valid state estimate exists (`hasEstimate()`) and the robot has been upright for about 0.5 s, checks roll, pitch and the trunk's height over its lowest foot (joint angles and IMU). Fall thresholds: 0.8 rad roll, 1.0 rad pitch, 0.15 m height, 0.10 m while a policy walks. Violations latch driver damping. |
| Supervisor / operator arbiter | Real config disables scripted automatic transitions, defaults to zero sticks and estimator mode, and leaves `[operator_input] enabled = false`. The separate simulation operator profile runs the arbiter: it starts damped; a fresh neutral arm edge clears its own latch, a separate edge starts stand-up, then sensed stand-up completion and settled balance gate further advance. |

Driver damping is servo mode with `kp=0`, `kd=2`, desired velocity zero and no feedforward
torque. The driver latch does not clear just because state or remote data returns.
Fall and deadman violations must persist for about 50 ms. Upright arming uses
0.17 m height (0.12 m for a policy) and 0.5 rad tilt thresholds. In loopback that height
is 0.06 to 0.07 m for a robot that lies, 0.14 to 0.16 m in the policy's gait and 0.27 to
0.32 m for a robot that stands or trots with the MPC. The simulator's z is that of the
IMU, about 0.05 m more.
Check `MdlUnitreeDriver_estop_flags`: stale state `0x1`, remote/deadman `0x2`,
overrun `0x4`, fall `0x8`. Staleness recovery may resubscribe without re-arming.
The operator arbiter's re-arm is separate and does not clear driver faults; stop and
diagnose before a restart. The SDK remote stops being fresh after an all-zero timeout
(0.5 s in the physical profile); a frozen transmitter repeating its controls is not
distinguishable from live input by that check. `go2bench` uses driver safeguards only:
no supervisor fall gate or operator mode sequencer. Treat it as suspended bench tooling.

On startup use the reviewed profile with the robot lying down or suspended. With service
release enabled the driver waits for a received LowState, checks nonzero battery SoC
against its 20% software floor, checks/releases the onboard service, and requires a
successful check with an empty service name (LowState timeout 5 s; up to five release
attempts). SoC zero skips the battery check. Release
can make the robot slack. The driver publishes damping immediately and during bring-up.
Normal SIGINT/SIGTERM exits run cleanup and send 150 damping frames (about 0.3 s), then
deactivate; no final mode-off frame is guaranteed. DDS resources with live callbacks are
left to process exit to avoid teardown races. Do not rely on a software exit, crash,
power loss or killed process to damp the robot; verify firmware response in controlled
conditions. Never power down standing; support or lower the robot into damping first.

## Loopback and operator acceptance

```bash
# From /app in the dev container, after make go2:
python3 -m pytest -q evaluation/tests/test_go2_hardware_config.py
python3 evaluation/hardware/run_loopback.py --stage all
GO2_LOOPBACK=1 python3 -m pytest -q evaluation/tests/test_go2_loopback.py
python3 evaluation/hardware/run_operator_acceptance.py
```

Builds and stages the C++ bridge in `data/loopback/sim/` (1 ms harness scene, no submodule
writes). The harness uses private Xvfb unless `--display` is supplied, allows the startup
pose to settle, and restarts the plant for each stage. Do not run multiple plants on domain
1 or multiple controllers sharing the Go2 log and ports. Pausing the viewer is a plant
fault, not a deterministic reset. Read `data/loopback/<timestamp>/RESULTS.txt` and open
the logs/probe data; screenshots are supplementary.

| Stage | Gate implemented by the harness |
|---|---|
| 0 (separate) | Bazel tests plus static config and export parity checks. |
| 1 | `go2probe lowstate`: rate >400 Hz, non-decreasing ticks, quaternion norm within 0.01 of one and finite joints. Probe may print a valid result despite a DDS teardown error. |
| 2 | `go2bench probe-signs` uses adaptive per-axis position steps; `probe-sat` checks per-axis wire saturation. Both must pass before stand. |
| 3 | `go2bench stand` with bench gains 60/5 and 2 s ramp; final max joint error <0.2 rad is the code's gate. Check the actual stand, too. |
| 4 | Scripted stand-up → balance → zero-command MPC trot. Checks runtime/log health, that fall detection armed and saw no fall, and ≥60% upright probe samples (|qw| >0.95 and z >0.17 m). Travel is diagnostic. |
| 5 | Exported joint-PD policy, scripted 0.4 m/s, same health/upright checks plus forward travel ≥1 m. |
| 6 | Kill the simulator mid-bench run. Verify staleness latch and continuity of CRC-valid damping frames with `go2probe lowcmd`. |
| 7 | Roll/height limit, absent-deadman and frozen-simulator (0.5 s) injections. Check warning, latched estop bit in CSV, and drop below 0.20 m while the controller is running. After the freeze also: fresh state again, and the robot stays down. |

Loopback ignores firmware CRC acceptance and servo header/mode semantics, has no real
motion-service switch or LowCmd-loss watchdog, and does not reproduce real actuator
dynamics, state delays/noise, thermal/BMS data or foot-load feedback. It can hold a stale
command when the controller disappears. Stage 6 checks the driver's response to **plant**
loss; it is not a test of firmware behavior after controller loss. The loopback tests are
timing sensitive; run without competing CPU-heavy jobs.

Stage 5 uses `[rl_policy] line = "joint_pd"`, validates deployment dimensions and prewarms
inference. It holds 1 s then ramps over 2 s before policy control with decimation 10.
The loopback profile sets `contact_observer_enable`: the policy's forward speed input is then
0.07 m/s too high on average, because one foot slips; without it the error grows past 0.4 m/s
within a minute. The real profile does not set it: the observer reads joint torques and has not
been compared with the contacts of the real robot.
Missing/bad model fails startup; inference errors can hold the last action. Only the
joint-PD line is wired into Go2; the residual exporter does not make residual-WBC
deployable. Use a trusted checkpoint and confirm FK/KF-observation, action, gain and
manifest parity before actuator testing. Example from `/app` with the checkpoint on
the mount:

```bash
python3 src/controller/tools/export_deploy_policy.py \
  --checkpoint /app/data/rudin/v1_seed1/model_1500.pt --line joint_pd \
  --output src/controller/data/policies/rudin_v1_seed1/
```

The operator test replays F710 input over `/dev/shm/ula_operator_f710`, with auto transitions
disabled, into `unitree_go2_loopback_operator`. Success requires standing and walking
(end height >0.25 m, travel >1 m by default), L2+B stop damping (end height <0.20 m),
and no automatic restart (<0.30 m travel after stop). A separate deliberate re-arm
returns only to passive. The `--deadman-drop-at` diagnostic targets deadman release,
not the whole scenario. `Supervisor` currently allows only the MPC gait in the operator
path; RL transitions are rejected. Check the saved run CSV and `RESULTS.txt`, and separately
validate a physical operator input and fault recovery before enabling it on a real robot.
In this profile, A arms/advances, R1 is the deadman and B requests passive. The arbiter
requires a released neutral dwell (0.30 s default) before a fresh A edge and settled
neutral balance (0.20 s) before gait. Reconnecting input must advance for the resync
dwell (0.25 s default) before it can be accepted.

## Read-only observer

From `/app`, run `python -m evaluation.hardware.observer` on an X display. It reads exported
records only and sends no commands. It defaults to
`src/controller/data/current/logs_go2.csv` (enable `[supervisor.log] enable = true`); use
`--csv` for a different log, `--status PATH` for optional JSONL, and `--probe PATH` for
simulator probe replay. Use `--demo` (and optionally `--duration 10`) for synthetic data;
Xvfb works for headless capture. There is no device or DDS path. Missing data is marked
unavailable, idle data stale, and demos are labelled. This is simulator evidence only.

The status stream takes one object per line; unknown keys are ignored. For example:

```json
{"t":12.5,"demo":false,"supervisor_state":"LOCOMOTION","operator":{"session":7,"sequence":421,"fresh":true},"arbiter":{"enabled":true,"armed":true,"mode":"LOCOMOTION","owner":"operator_arbiter"},"plant":{"healthy":true,"estop_flags":0},"command":[0.5,0,0],"body":[0.48,0,0]}
```

Inspect supervisor state, operator freshness/session, arbiter latch, plant age/rate and
estop bits, wire torque, command vs. body velocity, height and contact trust. A missing
field never means healthy or zero. Keys: 1–5 filter state, `a` all, `f` faults, `[`/`]`
window, Space pause, `q` quit. Run `python -m pytest -q evaluation/tests/test_observer_records.py`
for the pure record/source checks.

## Physical bring-up gates

Use these as review and test gates in order. **No in-tree result signs off the first real
run.** Keep the hardware profile in passive, verify isolation and restraints, and stop
the sequence at the first failed or unverified gate. Do not apply the loopback saturation
test unchanged to physical hardware.

| Gate | Required evidence before proceeding |
|---|---|
| H0 — Preflight | Confirm low-level-capable Go2 (EDU/EDU+), firmware/service, battery (bring-up target ≥80%), restrained support, clear area and operator remote. Verify host NIC (typical static 192.168.123.222/24, robot 192.168.123.161), profile interface and domain 0. Keep an immediate stop/physical support available. Verify runtime RT privilege/affinity, memory locking and measured ~500 Hz LowCmd before active behavior. |
| H1 — Listen only, then damping | Use the receive-only `./go2probe lowstate 5 0 <interface>`, not `go2bench listen` (which initializes the driver and can release the service/send damping). Check freshness, validity and all 12 joints/order/signs by hand. With robot supported, verify service release and firmware acceptance of the first damping frames; a valid probe CRC alone cannot establish motor acceptance. |
| H2 — Suspended actuation | Verify each mapped axis with individually bounded motion under an approved bench procedure. Check directions, no index swaps or leg crossing, effective safe limits, reliable L2+B damping and communications loss/recovery. Establish what firmware does on LowCmd loss separately. |
| H3 — Stand | Begin suspended and damped, check gain ramp and target pose (suspended max error target <0.1 rad); move to a supported ground stand only after reviewing operator gating, currents, heat, contacts and estimator health. Require stable stance for at least 30 s before gait. |
| H4 — MPC+WBIC walk | Ground motion waits for a validated physical operator path, legal transition gating and deliberate re-arm. Use conservative limits (initial ≤0.3 m/s), an external support and stop drills (firmware stop, passive, deadman and controller loss). Check rate, torque, tracking and estimator against independent measurements; target stable behavior for 5 min before progressing. |
| H5 — Joint-PD RL walk | Only after H4, with a reviewed export, observation parity and verified engage ramp; same limits, support and stop drills. Verify tracking, torque and rate under the real plant. Residual WBC is not a hardware option here. |

Before any real tests, resolve the [Go2 readiness items](open-issues.md#go2-readiness):
physical operator enablement, driver latch/remote fault recovery, measured real-time
performance, firmware/transport checks and missing thermal/joint monitoring. Simulation
does not justify overriding these gates. If restoring onboard control, confirm the
firmware's service-selection procedure and cooldown with the robot supported.
Record the service name and firmware (`mcf`, `sport_mode` or `ai_sport` can vary).
After release, check motor mode and measured damping on the supported robot; the
absence of a mode change can signal a rejected LowCmd.

## Common errors

- **No LowState:** check the interface and DDS domain. Keep loopback isolated on `lo`.
- **Loopback stands but Stage 5 does not walk:** read the probe and policy-load logs; verify
  model/manifest, mount, dimensions and stalls. Do not infer success from exit status alone.
- **No hardware motion after a fault:** diagnose the latch under restraint. Restored
  packets alone do not re-arm the driver.
