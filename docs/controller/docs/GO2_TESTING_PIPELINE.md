# Go2 Testing Pipeline — `unitree_mujoco` Loopback + Hardware Bring-Up

Status: **implemented; all loopback stages pass** (2026-10-21, results in
`docs/GO2_HARDWARE_MODE_PLAN.md` §14.2). Date: 2026-10-20.
Companion document: `docs/GO2_HARDWARE_MODE_PLAN.md` (hardware mode design;
phase references P0-P4 below map to its work breakdown).

Monorepo build: `make go2` (Bazel, in the dev container) installs `go2robot`,
`go2bench`, `go2probe` and the `go2*.sh` launchers into `src/controller/bin`
(`bin/` below) and the DDS libraries into `src/controller/lib`; `make
loopback` additionally builds the simulator and runs stages 1-7. The CMake
options and `build/` paths named in this record predate the import.

Plant version: the simulator now builds against **MuJoCo 3.11.0** (`@mujoco`,
the one MuJoCo of the Bazel graph), not the system MuJoCo 3.4.1 of the
2026-10 runs recorded below. Same model, same 1 ms harness timestep; contact
and solver defaults are MuJoCo's own and changed between those releases.

As-built entry points:
- Stage 0: `make test` + `python3 -m pytest
  evaluation/tests/test_go2_hardware_config.py`
- Stages 1-5 + regression: `python3 evaluation/hardware/run_loopback.py
  --stage all` (set `GO2_LOOPBACK=1` for the pytest wrapper
  `evaluation/tests/test_go2_loopback.py`)
- Simulator build + runtime directory: `bazel build
  @unitree_mujoco//:unitree_mujoco` and `evaluation/hardware/sim_runtime.py`
  (both driven by `run_loopback.py`)
- Probes: `bin/go2probe {lowstate,lowcmd}`, `bin/go2bench
  {listen,damping,probe-signs,probe-sat,stand}` (via `bin/go2*_sim.sh`)

---

## 1. Philosophy: three validation paths

The hardware mode is validated by running the **same `go2robot` binary**
against three different plants. Nothing is re-implemented per path; only the
DDS endpoint and config variant change.

| Path | Binary | Plant | Validates |
|---|---|---|---|
| **A** (existing) | `simulation` | MuJoCo via `MdlSimDriver` (in-process) | Control stack: MPC/WBIC/estimator/RL modules — the current evaluation harness, unchanged |
| **B** (new) | `go2robot` | `unitree_mujoco` over DDS (domain 1, `lo`) | The **hardware code path**: DDS transport, `LowCmd` encoding, CRC, joint mapping/signs, timing, watchdogs — plus full-stack integration |
| **C** (final) | `go2robot` | Real Go2 (domain 0, robot NIC) | Everything sim cannot model: firmware CRC acceptance, sport-service release, real latency/noise/actuator dynamics |

Path B is the heart of this pipeline: a controller bug caught there is caught
with zero risk; a bug that only path C can catch is listed in §8 so it is
checked deliberately, with an operator at the e-stop.

---

## 2. What `unitree_mujoco` is — and is not

Verified against the vendored source (`unitree_mujoco` @ `1eb6642`):

- **Use the C++ simulator** (`simulate/`). The Python one
  (`simulate_python/`) runs 200 Hz physics and applies commands inside the
  DDS callback thread (races, stale state) — not suitable for 500 Hz work.
- Bridge semantics: subscribes `rt/lowcmd`, publishes `rt/lowstate` at
  ~1 kHz; physics timestep is the MuJoCo default **0.002 s**; per motor
  `ctrl = tau + kp(q_des − q_meas) + kd(dq_des − dq_meas)` — the exact MIT
  law, clamped by actuator `ctrlrange` (**±23.7 / ±23.7 / ±45.43 N·m**, hip /
  thigh / calf).
- `LowState` fill: `q/dq/tau_est` live (actuator order FR, FL, RR, RL —
  matches our axis order); IMU quaternion `(w,x,y,z)`, body-frame gyro,
  gravity-inclusive body accel; `tick` = ms of sim time.
- Model conventions match the **SDK/hardware** (calf angles negative) — so
  the loopback exercises the same joint-sign mapping as the real robot.
- There is **no** sport-mode service emulation (`SportClient`/
  `MotionSwitcherClient` calls time out — irrelevant, we never call them in
  loopback), no LowCmd watchdog (last command is held forever), and
  **CRC / `mode` / `head` / `level_flag` are ignored** — see §8.
- Startup pose is invalid (`qpos0` puts knees 0.84 rad outside their limit,
  foot 3 mm into the floor); the `home` keyframe is never loaded. Every
  stage waits **1.0 s** after sim start before engaging.
- No headless mode: run under `xvfb-run`. No in-process reset API: restart
  the process per test. Isolation is per DDS domain.

---

## 3. Assets and environment

### 3.1 Layout

```
third-party/unitree_mujoco   unmodified upstream submodule (github.com/
                              unitreerobotics/unitree_mujoco @ 1eb6642, go2
                              model only, ~29 MB); built through the Bazel
                              overlay bazel/unitree_mujoco.BUILD, which drops
                              the dead "fmt" link of simulate/CMakeLists.txt
third-party/unitree_sdk2     submodule, @unitree_sdk2 overlay (prebuilt static
                              SDK + CycloneDDS), shared with the go2 binaries
@mujoco / @mujoco_simulate   MuJoCo 3.11.0 from source: the library (EnvPool's
                              BUILD file) and the simulate UI
                              (bazel/mujoco_simulate.BUILD)
```

### 3.2 Build and runtime directory (no bootstrap step)

`run_loopback.py` calls `sim_runtime.prepare_runtime()`, which builds
`@unitree_mujoco//:unitree_mujoco` with Bazel and lays out
`data/loopback/sim/` (gitignored, recreated per run):

```
bin/unitree_mujoco   copy of the Bazel-built simulator
lib/                 libddsc.so.0, libddscxx.so.0 (runpath $ORIGIN/../lib)
config.yaml          upstream config with robot go2, domain 1, interface lo
                     and the absolute scene path (read from <bin>/..)
model/go2.xml,assets symlinks into the submodule
model/scene_*.xml    the harness scenes (evaluation/hardware/scenes/)
model/go2_track.xml  go2.xml + a trackcom camera on base_link (generated;
                     fails loudly if the base_link anchor moved)
```

Nothing is written into the submodule; there is no scratch prefix and no
system MuJoCo.

### 3.3 Running the simulator (harness-managed, never manual)

The runner starts one simulator per stage from the runtime directory, on a
private Xvfb display it owns (`--display :N` reuses an existing one):

```bash
DISPLAY=:<xvfb> data/loopback/sim/bin/unitree_mujoco
```

- Domain, interface and scene come from `config.yaml`; CLI flags (`-r`,
  `-s`, `-i`, `-n`) still override it for manual runs, and `-s` accepts
  absolute paths.
- Domain allocation: loopback default **1**; parallel workers use
  `100 + worker_id`. One simulator per domain — two sims on one domain
  cross-talk silently.
- `go2robot` runs with `bin/go2_sim.sh` (`config/robots/unitree_go2_loopback`:
  `domain_id = 1`, `network_interface = "lo"`,
  `release_motion_service = false`).
- LogServer contention: each worker's config sets a distinct
  `[logserver] server_port` (5501, 5502, …) — do not run parallel workers
  against the default 5500.
- Screenshots use ImageMagick's `import` on the viewer's 3D viewport; when
  it is not installed the stages run without screenshots.

### 3.4 Probe tooling

- `evaluation/hardware/probe_lowstate.py` — independent subscriber
  (`unitree_sdk2py`, pip-installed in a venv) printing rate, `tick`
  monotonicity, quaternion norm, joint values. Used by Stage 1 so the
  **simulator** is validated independently of our controller.
- `evaluation/hardware/spy_lowcmd.py` — subscribes `rt/lowcmd`, decodes
  motor commands, verifies CRC correctness of our publisher and detects
  damping frames (`kp=0, kd=kd_damp`). Used by fault-injection tests.

---

## 4. Stage overview

| Stage | Runs | Needs robot? | Gate for |
|---|---|---|---|
| 0 — Static | build + config/manifest tests (pytest, ctest) | no | everything |
| 1 — Topic smoke | probe vs simulator | no | P1 |
| 2 — Command path | `go2robot` bench mode: one-joint torque/position probes | no | P1 (sign gate) |
| 3 — Low-level stand | `go2robot` PD hold at default pose | no | P1 |
| 4 — MIT-mode gait | `go2robot` full MIT stack, scripted commands | no | P2 |
| 5 — RL-mode rollout | `go2robot` RL line + exported policy | no | P3 |
| 6 — Regression | Stages 2-5 as a repeatable suite with metric thresholds | no | all merges |
| H0-H5 | Hardware bring-up checklist (§7) | **yes** | P4 |

---

## 5. Stage specifications

### Stage 0 — Static (no DDS)

1. Build: `bazel build //...` green (`simulation`, `robot`, `go2robot`,
   `go2bench`, `go2probe`), `bazel test //...` green (incl. new `test_unitree_joint_map`: axis↔motor↔sign table,
   `UnitreeJointMap.hh` unit-tested without DDS).
2. `evaluation/tests/test_go2_hardware_config.py` (new):
   - `config/versions/go2/*` and `config/robots/unitree_go2{,_loopback}/*`
     exist and parse; `robotlist.toml` references `version_name = "go2"`.
   - `[unitree_sdk2]` has `domain_id`, `network_interface`, topics, signs
     (12), offsets (12); loopback variant has `release_motion_service =
     false`; real variant `true`.
   - Real-robot variant: `exit_time <= 0`, `auto_transitions == false`,
     `state_source == "estimator"`, log allow-list contains no
     `MdlSimDriver_*` names.
   - Torque limits come from `control_params.toml` (not duplicated).
   - `[rl_policy]` manifest, when present, matches
     `test_parameter_parity.py` pins (dims, decimation, scales, defaults,
     kp/kd).
3. RL export parity (numeric, no robot): fixed obs vectors (checked-in
   `.npz`) replayed through the exported TorchScript vs the reference
   Python policy — max abs diff < 1e-6.

### Stage 1 — Topic smoke (simulator health)

Procedure: start simulator (domain 1), run `probe_lowstate.py` for 5 s.

| Check | Pass criterion |
|---|---|
| `rt/lowstate` rate | 900-1100 Hz (C++ bridge) |
| `tick` | monotonic, +1 ms per frame |
| Quaternion | ‖q‖ ∈ [0.99, 1.01], w ≈ 1 upright |
| Accel (upright settle) | `acc_z ≈ +9.81` m/s² |
| Joints | 12 finite values; after the 1 s settle, within knee/hip limits |
| `rt/lowcmd` from spy | none (controller not running) |

### Stage 2 — Command path: signs & saturation (the sign gate)

`go2robot` in bench mode (new `--bench` flag or `[unitree_sdk2] bench_mode`:
modules run, supervisor disabled, scripted command generator): with the
robot hanging, per joint j ∈ 0..11:

1. `kp=kd=0, tau = +0.5 N·m` for 0.5 s → expect `dq` sign **negative for
   thigh/knee axes, positive for abad** in quadcontrol convention (i.e.
   positive wire torque moves the joint opposite to quadcontrol's positive
   direction for thigh/knee — the §5.2 sign table verified live).
2. `tau = +100 N·m` (calf) → `tau_est` saturates at **45.43**; hip/thigh at
   **23.7**.
3. Position probe: `kp=20, kd=0.5, q_des = q_meas + sign·0.1` → converges
   without index swap (legs must not cross: FR command moves FR).
4. `spy_lowcmd.py` verifies our CRC computes correctly (sim ignores it — the
   spy is the checker) and sentinels appear when `kp=0`/`kd=0`.

**This stage is mandatory before any stand, in loopback AND repeated on
hardware (H2).**

### Stage 3 — Low-level stand (PD hold)

`go2robot` bench mode: damping 0.5 s → gain ramp 1 s → hold
`default_joint_positions` for 10 s with deployment gains (RL line: 20/0.5;
MIT stand reference: 40-60/1-5).

| Check | Pass criterion |
|---|---|
| Final joint error | ‖q − q_des‖∞ < 0.05 rad |
| Base height (from sim truth via spy metrics) | > 0.25 m |
| Torque | within limits, saturation duty < 5 % |
| Stability | no NaN, no fall, `state_age_us` < 5 ms throughout |

### Stage 4 — MIT-mode gait

`go2robot` full stack (`auto_transitions = true` for scripted runs):
STAND_UP → BALANCE_STAND → LOCOMOTION with a fixed velocity command script
(e.g. 0.3 m/s forward for 10 s, then yaw). Metrics from the LogServer CSV
(same variables the existing evaluation harness reads —
`MdlStateEstimator_*`, `MdlLegController_*`) plus sim-truth from the spy:

| Check | Pass criterion |
|---|---|
| Survival | no fall over 30 s script (flat scene) |
| Velocity tracking | mean error < 0.1 m/s on steady segments |
| Torque saturation duty | < 20 % |
| Estimator convergence | position drift < 0.1 m per 10 s vs sim truth; orientation error < 5° |
| Fault injection | (a) kill simulator → `go2robot` logs estop + publishes damping (spy verifies); (b) NaN command injection (test-only generator) → damped; (c) scripted tilt (sim external force) → `MdlGo2Safety` trips to PASSIVE |

Terrain variant: repeat on `scene_terrain.xml` — pass = no falls (metrics
informational).

### Stage 5 — RL-mode rollout

`go2robot` with `[rl_policy]` (PD line first, then WBC line):

1. **Obs/action parity assertion** (test mode): record 10 s of
   `MdlRLPolicy` obs/actions at the decimation rate; element-wise stats
   (mean/std per obs group) must sit within recorded bands from an envpool
   evaluation of the same checkpoint (bands checked in as JSON).
2. **Rollout**: engage sequence → 20 s policy run with a fixed command
   script; pass = survival, command tracking RMSE < 0.15 m/s, torque
   saturation duty < 20 %, `infer_time_us` p99 < 2 ms.
3. **Zero-order-hold check**: actions change only at decimation boundaries
   (assert from logs).

### Stage 6 — Regression

Stages 2-5 wrapped as `evaluation/tests/test_go2_loopback.py` (pytest,
marker `loopback`, skipped unless `GO2_LOOPBACK=1`), driven by
`evaluation/hardware/run_loopback.py --stage all`:
per-test simulator lifecycle (fresh process = deterministic reset), domain
per worker, logserver port per worker, artifacts (CSV + pass/fail JSON)
under `data/loopback/<timestamp>/`. Compare **metrics**, not traces — DDS
timing is nondeterministic.

---

## 6. Harness implementation summary

```
quadcontrol/
  pytest.ini                          # registers markers: loopback, go2_hardware, rl_export
  evaluation/hardware/
    sim_runtime.py                    # §3.2: Bazel build + runtime dir + Xvfb
    sim_launcher.py                   # start/stop simulator: domain, scene, xvfb, PID, logs
    probe_lowstate.py                 # independent lowstate subscriber (§3.4)
    spy_lowcmd.py                     # lowcmd verifier: CRC, sentinels, damping frames
    run_loopback.py                   # stage runner; artifacts to data/loopback/
    stages/                           # per-stage scripts + expected-metric configs
  evaluation/tests/
    test_go2_hardware_config.py       # Stage 0 (static)
    test_go2_loopback.py              # Stages 2-6 (marker: loopback)
    test_go2_policy_export.py         # RL parity (markers: rl_export)
  src/tests/
    test_unitree_joint_map.cc         # ctest: mapping/sign table
```

Reuse: `evaluation/core/configscan.py` for config assertions; LogServer CSV
conventions from the existing harness; `SimulatorLock` only where path A
(`simulation` binary) runs concurrently — path B workers isolate by
logserver port instead.

---

## 7. Hardware bring-up checklist (path C)

Every item requires the operator holding the remote (firmware **L2+B** =
immediate damping, always active) and, where noted, the robot suspended.

| Gate | Content | Pass criterion |
|---|---|---|
| **H0 — Pre-flight** | Unit is Go2 **EDU/EDU+** (AIR/PRO cannot do low-level dev); firmware version recorded; battery ≥ 80 %; host NIC static `192.168.123.222/24`, robot reachable at `192.168.123.161`; `CheckMode` service name noted (`mcf` / `sport_mode` / `ai_sport`) | checklist |
| **H1 — Passive listen** | `go2robot` started with commands disabled (bench mode); hand-move each joint; compare `q` signs/order against the Stage-2 table | all 12 joints match expected sign/direction; lowstate ~500 Hz; `motor_state.mode != 0` observed after first (damping) command — **CRC accepted** (the property loopback cannot validate) |
| **H2 — Actuation probes** (suspended) | Repeat Stage 2 on hardware: per-joint +0.5 N·m, saturation, small position steps | identical criteria to Stage 2; no leg crossing; remote L2+B verified to damp |
| **H3 — Stand** (suspended, then ground) | Release motion service (§5.7 of the plan) → damping stream → gain ramp → default pose hold | error < 0.1 rad suspended; on ground: stable stand ≥ 30 s, currents nominal |
| **H4 — MIT-mode walk** | `MdlGo2Safety` gating: deadman (R1), `max_vx = 0.3` initially; operator-driven `STAND_UP → BALANCE_STAND → LOCOMOTION` | 5 min stable walking at ≤ 0.3 m/s; estop drill performed (L2+B, B-button, kill process) |
| **H5 — RL-mode walk** | Same gating, PD-line policy first; engage ramp; `max_vx = 0.3` | 5 min stable; estop drill; observed obs stats within Stage-5 bands |

Between gates, always power down in damping state (Unitree manual rule).

---

## 8. What this pipeline cannot validate in loopback (by construction)

These are exactly why H1/H2 exist, and why Stages 4-5 results are
"logic/mapping/estimator" gates, not robustness guarantees:

| Gap | Consequence | Covered by |
|---|---|---|
| CRC / `mode` / `head` ignored by the simulator | A frame the real robot would drop works in loopback | spy_lowcmd (correctness) + H1 (acceptance) |
| No LowCmd watchdog in sim (last command held; `ctrl=0` from start) | Stream-loss behavior untestable in sim | fault injection (our own watchdog) + H4 estop drills |
| No sport-service emulation | Release procedure untested | H3 |
| Zero noise, zero latency, ideal torque source | Gains/estimator look better than reality | H3-H5 gradual ramp; conservative limits |
| `foot_force`, BMS, temperatures all zero in sim | Contact/power/thermal logic unvalidated | H3+ monitoring |
| PD applied per 1 ms bridge tick from perfect state | Firmware servo dynamics differ | H2/H3 gain checks |

Additional loopback operational notes: simulator startup "pop" (invalid
`qpos0`) — always wait 1 s; pause (space) / reset (backspace) exist but the
bridge keeps running — treat pause as fault injection, reset requires
process restart for determinism.

---

## 9. CI wiring

- Stage 0 + `ctest` on every merge (no DDS, no display).
- Stages 1-3 nightly (needs `xvfb`, ~3 min); Stages 4-6 weekly or on
  hardware/RL-path changes (needs `xvfb` + exported policy artifact).
- The envpool container is **not** required for any loopback stage (that
  container remains training-only; the RL export artifact is copied out).
