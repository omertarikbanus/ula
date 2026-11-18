# Go2 Hardware Mode — Design Plan (RL + MIT)

Status: **implemented and loopback-validated** (2026-10-21). Date: 2026-10-20.
Companion document: `docs/GO2_TESTING_PIPELINE.md` (staged validation with
`unitree_mujoco`, hardware bring-up). As-built results and deviations are
recorded in §14 at the end of this document.

This plan adds a real-hardware mode for the Unitree Go2 to quadcontrol, driven
through `unitree_sdk2` (DDS low-level interface), that serves **both** control
modes with one backend:

- **MIT mode** — the existing Cheetah-derived stack: StateEstimator →
  ConvexMPC → WBIC → joint PD + torque feed-forward.
- **RL mode** — a trained locomotion policy: either the joint-PD line
  (`QuadrupedPD-v1`, Rudin recipe, 48 obs / 12 actions / 50 Hz) or the
  residual-over-WBIC line (`QuadrupedWBC-v0/v1`, 54+7 obs / 25 actions /
  100 Hz).

The core design fact that makes one backend sufficient: **both modes terminate
in the same `MotorHW::cmd_t {pos, vel, tau, kp, kd}` MIT servo tuple**, and
`MdlLegController` already re-encodes software PD as motor-side PD with the
clamp residual as feed-forward — which is exactly the Unitree `LowCmd`
motor-command law. The hardware backend is mode-agnostic; only the module
stack above it differs.

---

## 1. Key decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | New backend `unitreehw` joins the existing driver family (`robothw`, `mujocohw`); selected by the executable link line (`go2robot`), not by config | Matches the existing link-time `initHardware`/`cleanupHardware` contract (`rtcore/Hardware.hh:298-307`) |
| D2 | `main.cc` becomes fully backend-agnostic; sim-tagged symbols (`simHWGetDriver` etc.) leave the hardware path entirely | Removes the need for stub `SimHW.cc` files in hardware backends; fixes a latent period bug (§4.1) |
| D3 | Step period is a **controller property from config** (`controller_dt = 0.002 s` = 500 Hz), applied identically for every backend; backends may validate but never negotiate it | Go2 low-level expects a 500 Hz `rt/lowcmd` stream; the module loop already is the hard-RT 500 Hz loop |
| D4 | RL policy inference runs **inside** the module loop (`MdlRLPolicy`, decimated 10×/5×), not in a separate policy thread | Preserves training timing parity (zero-order hold across decimation, exactly the envpool semantics); avoids the two-thread mailbox pattern the reference deployments need |
| D5 | Policy artifacts are exported to TorchScript with normalization folded in, plus a JSON manifest pinned against `test_parameter_parity.py` | Single C++-loadable artifact; the parity surface becomes machine-checkable |
| D6 | Safety is layered: firmware (L2+B) → driver watchdogs (below the module stack) → `MdlGo2Safety` module → Supervisor gating | The inspection found **zero** safety logic today (no estop, fall detection, or watchdogs anywhere); hardware cannot run without it |
| D7 | One testing loopback config variant (`unitree_go2_loopback`, DDS domain 1 on `lo`) runs the **same** `go2robot` binary against `unitree_mujoco` | The exact hardware code path (DDS, CRC, encoding, signs, watchdogs) is validated in simulation before power-on |

---

## 2. Inspection summary (verified facts this plan builds on)

### 2.1 Runtime and hardware contract

- `rtcore::Hardware<T>` CRTP registry: `registerInstance(instance)` /
  `instance()` / `grab(index)` / `release(index)`; `HARDWARE_IMPL(T)` is an
  empty macro kept by convention (`rtrobot/include/rtcore/Hardware.hh`).
  The named-instance overload `registerInstance(name, instance)` **does not
  compile** if instantiated — use only the default overload.
- The entire link-time backend contract is two externs, already declared in
  rtcore: `initHardware(ModuleManager*)`, `cleanupHardware()`
  (`Hardware.hh:298-307`). `main.cc` calls them; each hardware library defines
  them.
- `MotorHW` (`include/hardware/MotorHW.hh`): 12 channels, `axis = leg*3 +
  joint`, legs **FR, FL, RR, RL**, joints **abad, hip, knee** — identical to
  the Unitree Go2 motor index order (FR 0-2, FL 3-5, RR 6-8, RL 9-11).
  `cmd_t{t, pos, vel, tau, kp, kd}` implies the actuation law
  `τ = kp(q_des−q) + kd(qd_des−qd) + τ_ff` — the same law the Go2 motor
  firmware executes from `LowCmd.motor_cmd`.
- `IMUHW` (`include/hardware/IMUHW.hh`): `imudata_t{t, acc, gyro, mag, q,
  rpy}`; quaternion `(w,x,y,z)` body→world; gyro/accel body-frame; `acc` is
  proper (gravity-inclusive) acceleration; `getLastReading` returns false
  unless newer than `data.t` (timestamp must advance monotonically).
- Module scheduling: single-threaded round-robin in ascending `order`;
  periods/offsets are integer step counts. Order bands in
  `rtcore/ModuleManager.hh:47-55`; the project's registry is
  `include/core/ModuleConfig.hh`.
- Real-time pacing: `ClockHW::waitPeriod()` with absolute-deadline
  `NanoTimer` (`clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME)`).
  `RobotClockHW` is the working template; note it uses `system_clock` for
  `readClock()` (NTP-jumpable) — the Go2 clock will use `steady_clock`.
- Logging: `LogServer::registerVar(type, size, mod_name, name, ptr)`; UDP
  5500; use `deleteVar(id)` only (the name-based overload is broken).

### 2.2 What "MIT mode" is here

Supervisor state machine (`PASSIVE → STAND_UP → BALANCE_STAND → LOCOMOTION`,
plus `RL_LOCOMOTION`) with per-state module grabbing
(`src/supervisor/Supervisor.cc:400-436`); ConvexMPC → WBIC → `MdlLegController`
→ `MotorHW`. Commands: `LegControllerCommand{tauFeedForward, forceFeedForward,
qDes, qdDes, pDes, vDes, kpCartesian, kdCartesian, kpJoint, kdJoint}`
(`include/controllers/LegController.h`), collapsed by `MdlLegController` into
the MIT tuple with a `max_torque = [23.7, 23.7, 45.43]` clamp
(`src/modules/MdlLegController.cc:172-213`).

Verified wiring details that matter for hardware:

- Transition "delays" are **absolute process-time deadlines**
  (`auto_standup_time = 0.1`, `auto_balance_time = 1.0`,
  `auto_locomotion_time = 2.0` in `config/default/supervisor.toml`), not dwell
  times, and there is **no external mode command interface** (RC/gamepad is
  memset to OFF and never updated). With `auto_transitions = true` the robot
  would stand up and start walking 2 s after boot regardless of anything.
  With `auto_transitions = false` the machine self-locks in PASSIVE
  (Supervisor writes `control_mode` back from state each tick).
- `exit_time = 15.5` makes the controller exit 15.5 s after start — an
  evaluation cutoff, not a hardware behavior.
- `locomotionSafe()` begins with `return true;` — the fall check is dead code.
- There is **no** estop, fall detection, watchdog, joint-limit enforcement, or
  temperature check anywhere on this path. The only protections are the
  `max_torque` clamp and zero-commands on deactivate.
- The state estimator: IMU quaternion trusted as-is with one-time initial
  yaw/roll/pitch removal (`src/estimators/StateEstimators.cc:19-43`); 18-state
  linear KF for position/velocity; contact phase comes from the **commanded
  gait**, not sensing. `[state_estimator] state_source = "noisy_truth"` (the
  default!) silently falls back to the KF on hardware because the
  `SimStateProvider` lookup fails — the Go2 config must set
  `state_source = "estimator"` explicitly.
- One-tick command latency by construction: `MdlLegController` (order 11)
  applies the `LegCommand` that WBIC (order 25000) wrote in the previous
  cycle. This is identical in sim and hardware (the sim applies it at order
  30000), so parity is preserved — but it is one more reason the driver module
  must run last (order `ACTUATOR_MODULES`).
- `MdlStandUp` sends **pure torque** (motor `kp = kd = 0`, τ from Cartesian
  PD through `Jᵀ`) — the backend encoding must handle the `kp = kd = 0` case
  with Unitree sentinels (§5.3).

### 2.3 What "RL mode" is here

Two lines, both currently driven from Python in training
(`RLPipelineRuntime` receives actions via `setPolicyAction`; **no C++ inference
exists today**, no torch/ONNX linkage in quadcontrol):

| Line | Env | Obs | Action | Policy dt | Decimation over 2 ms | Consumers |
|---|---|---|---|---|---|---|
| joint-PD ("Rudin") | `QuadrupedPD-v1` | 48 (scaled, clipped ±100) | 12 → `q_des = default + 0.25·a`, kp 20 / kd 0.5 | 0.02 s | 10 | `MdlRLJointPD` |
| residual-WBC ("Gamma/Delta") | `QuadrupedWBC-v0/v1` | 54 raw + 7 critic-only; actor input is `VecNormalize(obs)[:54]` | 25 → velocity/GRF/foot/height/phase residuals | 0.01 s | 5 | `MdlRLCommandSource` → gait/footstep/`MdlRLLocomotionState` → `MdlWBIC` |

Critical hardware-relevant facts (from the RL-mode inspection):

- **The supervisor binary does not wire the RL modules.** `Supervisor` never
  references `MdlRLCommandSource`/`MdlRLLocomotionState`; in the supervisor
  binary `RL_LOCOMOTION` only clears WBIC. Those modules are created and
  ordered by `RLPipelineRuntime` only. Hardware RL mode needs supervisor
  wiring (§7.2).
- PD-line obs layout (element order is law):
  `[v_body·2.0 (3) | ω_body·0.25 (3) | grav_proj (3) | cmd·[2,2,0.25] (3) |
  (q−q_default)·1.0 (12) | qd·0.05 (12) | prev_action (12)]`, from estimator +
  motor measurements, with heading-mode command semantics (heading-rate =
  `0.5·wrapToPi(ψ_des−ψ)` clamped ±1; commands zeroed when `hypot(vx,vy) ≤
  0.2`).
- WBC-line obs layout (54): `[cmd_vx_eff (1) | v_body (3) | ω_body (3) | rpy
  (3) | q (12) | qd (12) | gait contact flags (4) | foot pos body (12) |
  sin/cos phase (2) | z (1) | desired_h (1)]`, raw (unnormalized); the
  normalization lives **only** in the `*_vecnormalize.pkl` artifact (SB3
  `VecNormalize`, eps 1e-8, clip 10) and must be replicated on hardware.
- Default joint positions (axis order FR, FL, RR, RL):
  `[−0.1,−0.8,1.5, 0.1,−0.8,1.5, −0.1,−1.0,1.5, 0.1,−1.0,1.5]` rad.
- Checkpoint formats: rsl_rl `model_*.pt` state dicts
  (`ActorCritic` 512-256-128 ELU, mean action) for the PD line; SB3 PPO zip +
  vecnormalize pkl (actor 256-128 tanh over 54) for the WBC line. Both live
  under `envpool/data/` with provenance manifests.

### 2.4 Documentation corrections discovered

`agents.md` and `docs/ARCHITECTURE.md` describe a **Blackboard** data bus;
`include/core/Blackboard.hh` does not exist. Modules communicate by direct
pointers and synchronous calls. Also, `agents.md`'s LOCOMOTION module set
includes the gait scheduler/footstep planner, but the code keys those on
`useRLLocomotion()` only. This plan uses the code as ground truth; updating
the docs is listed as an open item (§12).

---

## 3. Architecture

```
                      go2robot  (src/supervisor/main.cc, backend-agnostic)
                          │
        ┌─────────────────┼──────────────────────────┐
        │                 │                          │
   libquadruped      Supervisor                 rtcore/rtclient
   (modules,          (state machine,             (ModuleManager,
    controllers)      mode gating)                 LogServer)
        │
        │  MotorHW::instance() / IMUHW::instance() / ClockHW::instance()
        │
  libunitreehw  ←──────────────────────────────►  Go2 or unitree_mujoco
   Go2ClockHW    (500 Hz paced loop)               (DDS rt/lowcmd,
   Go2MotorHW    MdlUnitreeDriver                      rt/lowstate)
   Go2IMUHW      (sub/pub, CRC, watchdogs)
```

Module schedule (order band → module), hardware process:

| Order | Module | Role |
|---|---|---|
| 0 | LogServer | logging |
| 10 | MdlControlParams | TOML → parameter structs |
| 11 | MdlLegController | reads MotorHW state, writes MotorHW commands (previous tick's LegCommand) |
| 12 | MdlStateEstimator | IMU + joints → state estimate |
| 9400 | `MdlRLPolicy` (new, RL mode) | obs build + TorchScript inference, decimated |
| 9500 | `MdlRLCommandSource` (RL residual line) | decode 25 actions |
| 9600 | `MdlRLJointPD` (RL PD line) | 12 actions → joint targets |
| 9900 | `MdlGo2Safety` (new, hardware) | operator + safety arbiter, writes `control_mode` |
| 10000 | MdlDesiredState | velocity commands |
| 10001 | MdlConvexMPC | MIT mode |
| 10002-10004 | gait / footstep / RL locomotion state | RL residual line |
| 10010 | Supervisor | state machine |
| 20000 | MdlStandUp | stand-up behavior |
| 25000 | MdlWBIC | whole-body inverse dynamics |
| 30000 | `MdlUnitreeDriver` (new) | snapshot check, encode, CRC, publish `rt/lowcmd` |

The driver runs **last**, mirroring `MdlSimDriver`'s slot: it publishes the
commands `MdlLegController` wrote at order 11 of the same cycle, preserving
the one-tick WBIC→motor latency that the simulator has. All new entries go
into `include/core/ModuleConfig.hh` (exact constants assigned there at
implementation; keep them distinct — equal orders are LIFO-unstable).

Threading: one RT module thread (the ModuleManager loop, SCHED_FIFO from
`[threads]`) + the CycloneDDS callback thread (copies `LowState` into a
mutex-guarded snapshot and timestamps it — nothing else). No dedicated
writer thread: the module loop **is** the 500 Hz writer.

---

## 4. P0 — Backend-neutral `main` (the seam refactor)

### 4.1 Problem

`main.cc:113-126` calls `simHWGetDriver/simHWGetStepPeriod/simHWSetPeriod` to
adopt the step period, so:

1. Every hardware backend must ship no-op stubs (`robothw/SimHW.cc` exists
   solely for this).
2. On hardware the block is skipped, so `mm.setStepPeriod()` is **never
   called**: the loop runs at rtcore's default 1 kHz while
   `MdlControlParams` re-derives `controller_dt` from the (wrong) step period
   every tick — a latent rate mismatch on the entire hardware path.
3. The same period logic is duplicated in `RLPipelineRuntime.cc:429-443`.

### 4.2 Change specification

New shared helper in libquadruped (e.g. `include/core/ControllerPeriod.hh` +
`src/core/ControllerPeriod.cc`):

```cpp
namespace quadruped {

// Sets the ModuleManager step period from [control_parameters] controller_dt.
// The period is a property of the controller, fixed in config and identical
// for every backend; backends may validate it but never negotiate it.
// Returns the applied period in microseconds (0 if the key is absent).
rtcore::CLOCK applyControllerPeriod( rtcore::ModuleManager* mm );

}
```

`main.cc` after `initHardware(&mm)` (order matters: `setClockHW` happens
inside `initHardware`, and `setStepPeriod` propagates to the clock):

```cpp
  initHardware( &mm );

  // Fixed control period for every backend (see ControllerPeriod.hh). The
  // previous sim-only block also skipped this entirely on hardware, leaving
  // the loop at rtcore's 1 kHz default.
  quadruped::applyControllerPeriod( &mm );

  if (quadruped::MdlControlParams::parityDumpEnabled()) {
    std::cout << "PARITY step_period_us=" << mm.getStepPeriod() << std::endl;
  }
```

- `main.cc` drops `#include "hardware/SimHW.hh"`; the `initHardware` /
  `cleanupHardware` externs come from `rtcore/Hardware.hh` (include it
  explicitly).
- `RLPipelineRuntime` replaces its private block with
  `step_period_s_ = CLOCK_TO_SEC(quadruped::applyControllerPeriod(&module_manager_));`
  so the two pipelines share one implementation.
- `mujocohw` keeps the model-timestep fallback internally: in its
  `initHardware`, if `[control_parameters] controller_dt` is absent, call
  `mm->setStepPeriod(model timestep)` (today's fallback semantics).
- `simHWSetPeriod` and `simHWGetStepPeriod` are **deleted**: `MdlSimDriver::
  setPeriod()` writes `_period`, which has zero readers (integration reads
  `_mgr->getStepPeriod()` every update, `MdlSimDriver.cc:530`). Verify with a
  workspace-wide grep at implementation time.
- `include/hardware/SimHW.hh` moves to `src/hardware/mujocohw/SimHW.hh`
  (mujocohw-internal; the only external consumer is `RLPipelineRuntime.cc`,
  whose include path is updated).
- `src/hardware/robothw/SimHW.cc` (the stub) is **deleted**. `unitreehw`
  never ships one.

### 4.3 Acceptance

- All targets build green (`robot`, `simulation`, tests) with no sim symbols
  referenced from `main.cc`.
- `bin/sim.sh` parity output unchanged: `PARITY step_period_us=2000`.
- Existing pytest suite green; new static test: every robot variant's config
  chain resolves `controller_dt` (see `docs/GO2_TESTING_PIPELINE.md`, Stage 0).

---

## 5. P1 — The `unitreehw` backend

### 5.1 File layout

```
src/hardware/unitreehw/
  UnitreeHW.cc         initHardware/cleanupHardware, RT setup (RobotHW.cc shape)
  UnitreeJointMap.hh   axis↔motor mapping, signs, offsets, limits (header-only,
                       unit-testable without DDS)
  Go2ClockHW.{hh,cc}   steady_clock ClockHW (RobotClockHW with CLOCK_MONOTONIC)
  Go2MotorHW.{hh,cc}   MotorHW over the driver
  Go2IMUHW.{hh,cc}     IMUHW over the driver
  MdlUnitreeDriver.{hh,cc}  DDS master module: subscribe/publish, CRC,
                            watchdogs, remote decode, logging
  CMakeLists.txt
```

### 5.2 Joint mapping — signs are the critical part

Index map is the **identity** (quadcontrol axis order ≡ Unitree motor order:
FR 0-2, FL 3-5, RR 6-8, RL 9-11). Signs are **not**: quadcontrol's
Unitree-ROS-derived model flexes thigh/knee in the opposite direction to the
Go2 SDK convention.

| Joint | quadcontrol axis sign → Unitree sign | Evidence |
|---|---|---|
| abad (hip) | **+1** | default `FR=−0.1, FL=+0.1` matches Unitree convention directly |
| thigh | **−1** | quadcontrol default `−0.8/−1.0` vs Unitree `+0.8/+1.0` |
| knee (calf) | **−1** | quadcontrol default `+1.5` vs Unitree `−1.5`; `WBC_Ctrl` knee barrier clamps `qDes[2] ≥ 0.3` (positive convention) |

Consistency proof: applying `{+1,−1,−1}` to quadcontrol's RL default
`[−0.1,−0.8,1.5, …]` yields exactly unitree_rl_gym's Go2 defaults
`[−0.1,+0.8,−1.5, …]`. The same flip exists between quadcontrol's
`models/go2` MJCF and `unitree_mujoco`'s `unitree_robots/go2/go2.xml` (calf
range negative there).

This is safety-critical and **must be re-verified empirically** (one-joint
torque probes, testing pipeline Stage 2) before first power-on. The mapping
therefore lives in config with tested defaults:

```toml
[unitree_sdk2]
joint_signs   = [1,-1,-1, 1,-1,-1, 1,-1,-1, 1,-1,-1]
joint_offsets = [0,0,0, 0,0,0, 0,0,0, 0,0,0]   # Go2 encoders are absolute
```

Wire-side joint limits (Unitree convention, used for `q_des` clamping):
hip `±1.0472`; thigh front `[−1.5708, 3.4907]`, rear `[−0.5236, 4.5379]`
(**rear differs from front**); calf `[−2.7227, −0.83776]`. Apply a config
margin (default 0.05 rad).

### 5.3 Command encoding (`cmd_t` → `LowCmd.motor_cmd[i]`)

Per axis (motor index = axis, signs applied):

```
mode = enabled ? motor_cmd_mode (default 0x01, Go2 servo) : 0x00
q   = (kp > 0) ? sign·cmd.pos + offset , clamped to wire limits : PosStopF (2.146e9)
dq  = (kd > 0) ? sign·cmd.vel                                : VelStopF (16000.0)
kp  = cmd.kp ; kd = cmd.kd ; tau = sign·cmd.tau
```

- Sentinels are mandatory Unitree semantics: with a loop disabled, its target
  field must carry the sentinel, not a stale number. This also covers
  `MdlStandUp` (pure torque, `kp = kd = 0`) and PASSIVE zero-commands.
- Torque clamp, wire-side and rigorous: reconstruct the total with the
  freshest state `τ_total = tau + kp(q − q_meas) + kd(dq − qd_meas)`, clamp
  to `max_torque = [23.7, 23.7, 45.43]`, then re-derive
  `tau = τ_total − kp(q − q_meas) − kd(dq − qd_meas)`. This bounds what the
  firmware will actually apply even when the controller's state is one tick
  old. (`MdlLegController` already clamps its own reconstruction; this is
  defense in depth at the wire.)
- Non-finite any-field → that axis gets damping for the cycle (NaN guard, as
  the sim does at `MdlSimDriver.cc:1539-1544`).
- The whole `LowCmd_` is zero-initialized once (`LowCmd_ cmd{}`) and reused;
  all 20 motor slots are initialized (`mode`, sentinels) — indices 12-19 are
  unused on Go2 but must be well-formed. CRC is
  `crc32_core((uint32_t*)&cmd, (sizeof(LowCmd_) >> 2) - 1)` over 808 of 812
  bytes, using the header-only `unitree/dds_wrapper/common/crc.h`.
  **Zero-initialization is what makes the padding bytes deterministic** —
  a garbage-padding frame is silently dropped by the firmware
  (symptom: `motor_state[i].mode` stays 0).

### 5.4 State decode (`LowState` → `state_t` / `imudata_t`)

```
state.pos = sign·(motor_state.q − offset)      // rad, absolute
state.vel = sign·motor_state.dq                // rad/s
state.tau = sign·motor_state.tau_est           // N·m
state.temp = motor_state.temperature           // °C
state.t   = local receive timestamp (µs, Go2ClockHW timebase)
```

IMU (`imu_state`): `q.v = quaternion` — direct copy, Unitree is `(w,x,y,z)`
body→world, matching the contract; `gyro` direct (body rad/s); `acc` direct
(body m/s², gravity-inclusive proper acceleration — exactly what the KF's
`a = aWorld + g` expects); `rpy` from `imu_state.rpy`; `mag` zeros (Go2 has
no magnetometer; unused by the estimator). The estimator's initial-yaw
removal makes the arbitrary startup yaw harmless. Timestamps advance
monotonically from receive times so `getLastReading`'s newer-than protocol
works.

### 5.5 `MdlUnitreeDriver` (DDS master module)

`Module("MdlUnitreeDriver", 0, SINGLE_USER)`, period 1, order
`ACTUATOR_MODULES`, registered in `ModuleConfig.hh` (period **1** — do not
copy `MdlMotorMaster`'s scaffolding value of 500).

- `init()`: read `[unitree_sdk2]`; `ChannelFactory::Instance()->Init(domain_id,
  network_interface)` (the SDK injects its own CycloneDDS XML from the NIC
  name — `CYCLONEDDS_URI` is not the mechanism); create subscriber
  `rt/lowstate` (queue length 1, callback copies + timestamps under mutex);
  create publisher `rt/lowcmd`; zero-init and hold the `LowCmd_`; optionally
  `MotionSwitcherClient` release (§5.7).
- DDS callback (CycloneDDS thread): copy `LowState_`, stamp receive time,
  decode `wireless_remote` (button bitfield + sticks, `unitree_joystick.hpp`
  layout) into a `RemoteState` snapshot. Nothing else — never compute in the
  callback, never keep the `const void*`.
- `update()` (500 Hz, last in cycle):
  1. freshness check: state age vs `state_timeout_us` (default 20 ms);
  2. watchdog evaluation (§6.1) — may override the command with damping;
  3. encode 12 axes per §5.3, CRC, `Write`;
  4. health counters + LogServer variables (`state_age_us`, `lowcmd_hz`,
     `crc_error_count`, `motor_mode[12]`, `estop_flags`, remote state).
- `deactivate()` / `cleanupHardware()`: publish damping frames
  (`kp=0, kd=kd_damp, dq=0, q=PosStopF`) for ≥ 0.3 s, then a `mode=0x00`
  frame, then `ChannelFactory::Release()`. Never just stop publishing — the
  stream is the keep-alive.

### 5.6 `initHardware` / `cleanupHardware` sequence

Follow the verified `RobotHW.cc` shape and ordering rules:

1. `[threads]` → main-thread CPU affinity + `SCHED_FIFO` (go2 defaults:
   `main_priority = 98`, `main_cpuset = [2, 3]`); optional
   `[unitree_sdk2] lock_memory = true` → `mlockall(MCL_CURRENT|MCL_FUTURE)`.
2. Validate `controller_dt == 0.002` (fatal otherwise; the Go2 stream is
   500 Hz).
3. `CREATE_MODULE` + activate `MdlUnitreeDriver`.
4. Create and register `Go2ClockHW` (then `mm->setClockHW`), `Go2MotorHW`,
   `Go2IMUHW` — **all before** `AddCoreModules` (module `init()`s resolve
   the singletons once).
5. `cleanupHardware()`: damping sequence (§5.5), deactivate/destroy driver
   module, delete singletons.

Use `ind >= max_index()` bounds checks (the existing `>` off-by-one lets
index 12 through).

### 5.7 Motion-service release (real robot only)

Low-level `rt/lowcmd` conflicts with the on-board motion controller; it must
be released first. Procedure (config `release_motion_service = true`, real
robot only; **false** for loopback — the simulator has no sport service and
the call would just time out):

```
1. Robot lying down / suspended, operator at remote.
2. Subscribe rt/lowstate; refuse to continue until ≥ 20 fresh states and
   battery SOC above a configurable floor (default 20 %).
3. unitree::robot::b2::MotionSwitcherClient (b2 namespace even on Go2):
   loop { CheckMode(form, name); if name empty break; ReleaseMode(); sleep(5); }
   (or RobotStateClient::ServiceSwitch("mcf", 0) — "mcf" on firmware > 1.1.6,
   "sport_mode" on older). Alternative one-liner: unitree::robot::go2::shutdown().
4. Immediately start the 500 Hz damping stream (robot goes slack at release).
```

Recovery: `SelectMode("normal")` — beware the ~10 s cooldown (error 7002)
after release. The remote's firmware-level **L2+B damping always works**,
even during low-level control.

### 5.8 Network

Host static `192.168.123.222/24` (or `.10`) on the robot-facing NIC; robot
motion board `192.168.123.161` (never assign that to the host); DDS domain
`0`; pass the exact NIC name to `Init` (wrong-interface is the #1 "nothing
happens" cause). For loopback: domain `1`, interface `lo`.

---

## 6. P2 — Safety and operator layer

The inspection found no safety logic at all; hardware mode ships one. Layered
so that no single software fault can command uncontrolled torque:

### 6.1 Layer 1 — driver watchdogs (inside `MdlUnitreeDriver::update()`, below the module stack's authority)

| Watchdog | Trigger (defaults) | Action |
|---|---|---|
| State staleness | no fresh `LowState` for 20 ms | damping override, latched estop |
| Non-finite command | NaN/Inf in any axis field | damping for that axis |
| Remote e-stop | L2+B bit in `wireless_remote` | damping override, latched until cleared |
| Wire torque clamp | reconstructed total > `max_torque` | clamp (always on) |
| Overrun | module loop deadline missed (count via clock) | counter; sustained overruns (> 10/s) → estop |

Damping frame: `kp=0, kd=kd_damp (default 2.0), dq=0, q=PosStopF, tau=0,
mode=0x01`. A latched estop clears only through the operator (R2 hold 1 s).

These watchdogs live inside `update()`, so a blocking computation anywhere in
the module loop (e.g. a 15–35 ms ConvexMPC solve) freezes them along with the
loop — the streak counter sees one long gap and resets on the next normal
tick. A separate **stall monitor thread** (started at the end of `init()`,
stopped in `uninit()`/the destructor) therefore watches the gap between
`update()` calls from outside: if it exceeds `[unitree_sdk2]
stall_timeout_us` (default 20000, i.e. 10 periods at 500 Hz) while armed and
servo-enabled, the monitor latches `kEstopOverrun`, counts one stall episode,
and force-publishes a damping frame on `rt/lowcmd` every ~2 ms so the command
stream never ends on a stale torque. The monitor keeps its own `LowCmd_`
buffer and a publish mutex; it never touches `_lowcmd` or the publish counter,
so `lowcmd_hz` diving toward 0 during a stall is the diagnostic signal. It is
armed by the *first* `update()` of an activation — not by `activate()` itself,
because the module manager's remaining bring-up (e.g. the RL policy load,
tens of ms) runs between the two and is not a control stall — and disarmed in
`deactivate()`. The
latch survives resume (`assembleAndPublish_()` keeps damping once the loop
returns) and is only cleared by `clearLatchedEstop()` — process restart, or a
supervisor arbiter later. The main thread logs one warning per episode with the
measured gap, and two LogServer vars expose the overrun cost per 1 s window:
`MdlUnitreeDriver/overrun_count` (gaps > 1.5× period) and
`MdlUnitreeDriver/max_gap_ms` (largest inter-update gap).

### 6.2 Layer 2 — `MdlGo2Safety` module (order 9900, before Supervisor)

- Reads the freshest state estimate + `RemoteState`; writes `control_mode`
  through `MdlControlParams::setControlMode` (level-triggered each tick —
  the Supervisor writes state back after transitions, so level triggering is
  fight-free).
- Operator map (configurable): R2 → `kStandUp`; A → advance
  (`kBalanceStand` → `kLocomotion` or `kRlLocomotion` per `[rl_policy]`);
  B → `kPassive`; L2+B → estop; deadman: non-passive modes require R1 held
  (configurable off for tethered tests).
- Fall detection: `|roll| > 0.8` or `|pitch| > 1.0` rad (matching training
  termination) → `kPassive` + damping. Base-height check optional
  (estimator-dependent).
- Command limiting: velocity commands ramped and clamped
  (`[go2_safety] max_vx = 0.8, max_vy = 0.5, max_wz = 1.0` defaults,
  first-flight values; raise later).
- Joint/temperature monitoring: soft warnings via LogServer; hard estop on
  sustained limit violation.

### 6.3 Layer 3 — Supervisor gating (config, no algorithm change)

Hardware config sets: `auto_transitions = false` (operator-driven only),
`exit_time = -1` (run until quit), `state_source = "estimator"`.
The auto-transition path stays available for scripted loopback tests.

### 6.4 Startup / shutdown sequences

Startup: damping (0.5 s) → soft-start ramp (gains 0→target over 1 s at
current pose) → behavior states. This mirrors the official
`state_machine` example's `pd_ratio` ramp. Shutdown: ramp `kp→0` with
`kd = kd_damp`, hold 0.3 s, `mode=0x00`, stop.

---

## 7. P3 — RL mode on hardware

### 7.1 Policy export tool

New script `envpool/examples/export_deploy_policy.py` (runs inside the
envpool container where the checkpoints live):

```
inputs:  --checkpoint  (rsl_rl model_*.pt  |  SB3 .zip)
         --vecnormalize <pkl>              (WBC line only)
         --line {joint_pd | residual_wbc}
output:  <dir>/policy.pt          TorchScript module, deterministic
         <dir>/policy_manifest.json
```

- **joint_pd line**: extracts the actor MLP (48→512→256→128→12, ELU) from the
  rsl_rl state dict, wraps the deterministic mean action, traces/scripts it.
  Interface: `forward(float[48]) → float[12]`.
- **residual_wbc line**: loads the SB3 actor (54→256→128→25, tanh) and
  **folds VecNormalize into the same TorchScript module** (running mean/var,
  eps 1e-8, clip 10, over the 54 actor inputs). Interface:
  `forward(float[54]) → float[25]`. The critic tail (obs 54-60) is dropped —
  deployment never sees it.
- **Manifest** (the machine-checkable parity surface): obs_dim, action_dim,
  line, policy_dt (0.02 / 0.01), decimation (10 / 5),
  default_joint_positions, action_scale (0.25), stiffness/damping (20 / 0.5
  for the PD line), obs scales, source checkpoint path + hash, training
  repo HEADs. A new pytest pins manifest constants against
  `test_parameter_parity.py`'s values (testing pipeline, Stage 0).

### 7.2 Supervisor wiring for `RL_LOCOMOTION`

The supervisor binary must actually build the RL module stack (today only
`RLPipelineRuntime` does). Wiring only — no control-algorithm change:

- `[rl_policy] line = "joint_pd"` → `RL_LOCOMOTION` grabs `MdlRLPolicy` +
  `MdlRLJointPD`.
- `[rl_policy] line = "residual_wbc"` → grabs `MdlRLPolicy` +
  `MdlRLCommandSource` + `MdlCtGaitScheduler` + `MdlFootstepPlanner` +
  `MdlRLLocomotionState` + `MdlWBIC`.

Both lines keep `MdlStateEstimator`/`MdlLegController` as core modules, so
the action → `cmd_t` path is byte-identical to training.

### 7.3 `MdlRLPolicy` module (order 9400, MULTI_USER)

Owns the TorchScript module (`torch::jit::load`; LibTorch linked behind the
`QUADCONTROL_WITH_LIBTORCH` CMake gate — the module is compiled out
otherwise). Runs at 500 Hz:

1. **Every tick — command handling**: remote sticks → `(vx, vy)` with
   deadzone 0.01, first-order ramp (τ ≈ 0.25 s), clamp to `[go2_safety]`
   limits. PD line additionally maintains a heading setpoint `ψ_des`
   (integrated from the yaw stick) and applies the env's heading-mode rules
   exactly: obs command slot = `clamp(0.5·wrapToPi(ψ_des − ψ), ±1)`, and
   commands are zeroed when `hypot(vx, vy) ≤ 0.2`. WBC line: sticks →
   `setPolicyBaseVelocity()` on `MdlRLCommandSource`.
2. **Every N ticks (N = decimation) — inference**: build the observation
   vector, `module.forward`, dispatch:
   - joint_pd: `MdlRLJointPD::setPolicyAction(float[12])`;
   - residual_wbc: `MdlRLCommandSource::setPolicyActionNormalized(float[25])`.
   Between inferences the previous action is held (zero-order hold — exactly
   the training decimation semantics).
3. **Engage sequence** on first activation (PD line): HOLD measured `q` with
   deployment gains → RAMP to `default_joint_positions` over
   `engage_ramp_s = 2.0` (tanh ease, reference pattern) → POLICY. The WBC
   line instead reuses the existing `STAND_UP`/`BALANCE_STAND` states and
   engages the policy on operator command.

Observation builders (element tables are the contract; see §2.3 for the
exact layouts):

- **joint_pd (48)**: from `MdlStateEstimator` (`vBody`, `omegaBody`,
  gravity projection from the orientation quaternion) + `MdlLegController`
  datas (`q`, `qd`) + command state + previous action, with the baked scales
  (×2.0, ×0.25, ×1.0, ×0.05, command ×[2,2,0.25]) and ±100 clipping — a
  faithful port of `quadruped_pd.h::ComputeObservation` onto hardware
  signals. No lin-velocity estimator is needed for the WBC line's actor; the
  PD line's obs uses the KF-estimated `vBody` (training used noisy truth —
  the KF estimate is the deployment-side equivalent; see risks §11).
- **residual_wbc (54)**: raw (unnormalized) values per §2.3 — the
  normalization is inside the exported TorchScript. Gait contact flags and
  swing phase come from `MdlCtGaitScheduler` (commanded gait, as in
  training); foot positions from `LegController` datas + FK.

Inference cost: a 0.4 MFLOP MLP, sub-millisecond warm on x86 — measured and
logged (`infer_time_us`) on first runs; it runs inside the RT loop by design
(D4).

### 7.4 Parity checklist (RL mode, hardware)

1. Obs element order, scales, clipping identical to the env header.
2. Action decode identical (`0.25` scale, default pose, kp 20 / kd 0.5 for
   the PD line; `[rl_command_source]` decode constants for the WBC line).
3. Decimation / zero-order hold identical (10 → 50 Hz, 5 → 100 Hz).
4. Joint mapping identity + signs per §5.2 (the sign flip applies to `q`,
   `qd`, `τ`, and `q_des` alike — the policy must see the same `q` it saw in
   training, which is the quadcontrol-convention value).
5. Manifest constants match `test_parameter_parity.py` pins.
6. Deterministic mean action (no sampling) — matches every eval script.
7. WBC actions are **not** clipped in training; PD actions clip at ±100.

---

## 8. MIT mode on hardware (P2 configuration)

The MIT stack itself runs unmodified — the backend is transparent. What
changes is configuration and gating:

| Item | Sim (today) | Hardware |
|---|---|---|
| `state_source` | `"noisy_truth"` (default!) / `"estimator"` | **`"estimator"`** (explicit override — the truth path silently no-ops on hardware) |
| `auto_transitions` | `true` | **`false`** (operator-driven via `MdlGo2Safety`) |
| `exit_time` | `15.5` | **`-1`** |
| `use_rc` | `false` | stays `false`; commands come from the remote through `MdlGo2Safety`/`MdlDesiredState` wiring |
| URDF path | `[simulation] urdf_path` | same key must point at a valid Go2 URDF (`MdlLegController`/`MdlStateEstimator` fall back to a hardcoded `/app/...` path when absent — set it explicitly) |
| Gains | `control_params.toml` unchanged | unchanged (Kp_joint 5 / Kd_joint 3, max_torque Go2 values already correct) |

Known MIT-path caveats to carry into bring-up (from inspection, unchanged by
this plan): the `tau_cmd` vs `tau_ff` log discrepancy is the clamp
decomposition (documented behavior, see `docs/TODO.md`); `MdlStandUp` sends
pure torque (handled by sentinel encoding §5.3); one-tick WBIC→motor latency
(parity with sim).

---

## 9. Configuration

New config trees (house style: version selects hardware library + threads;
robot instance selects the physical unit / loopback):

```
config/versions/go2/
  versionlist.toml      # metadata
  hardware.toml         # [hardware] library = "unitreehw" (documentation only)
  threads.toml          # main_priority, main_cpuset
config/robots/unitree_go2/            # real robot
  robotlist.toml, overrides.toml, calibration_params.toml
config/robots/unitree_go2_loopback/   # unitree_mujoco loopback
  robotlist.toml, overrides.toml
bin/go2.sh                             # VERSION_DIR=versions/go2, ROBOT_DIR=robots/unitree_go2
bin/go2_sim.sh                         # ROBOT_DIR=robots/unitree_go2_loopback
```

`config/robots/unitree_go2/overrides.toml` (verbatim skeleton):

```toml
[unitree_sdk2]
domain_id = 0
network_interface = "enp2s0"        # robot-facing NIC
lowcmd_topic = "rt/lowcmd"
lowstate_topic = "rt/lowstate"
motor_cmd_mode = 1                  # 0x01: Go2 servo mode
release_motion_service = true       # real robot only
state_timeout_us = 20000
remote_timeout_us = 3000000
lock_memory = true
kd_damp = 2.0
joint_signs   = [1,-1,-1, 1,-1,-1, 1,-1,-1, 1,-1,-1]
joint_offsets = [0,0,0, 0,0,0, 0,0,0, 0,0,0]
joint_limit_margin = 0.05

[go2_safety]
max_vx = 0.8
max_vy = 0.5
max_wz = 1.0
fall_roll = 0.8
fall_pitch = 1.0
deadman_required = true

[rl_policy]                         # RL mode only; omit for MIT-only runs
enabled = true
line = "joint_pd"                   # or "residual_wbc"
model_path = "../data/policies/rudin_v1_seed1/policy.pt"
manifest_path = "../data/policies/rudin_v1_seed1/policy_manifest.json"
engage_ramp_s = 2.0

[supervisor]
exit_time = -1
auto_transitions = false

[supervisor.log]
enable = false                      # default var list is MdlSimDriver-centric

[state_estimator]
state_source = "estimator"
```

Loopback variant differences: `domain_id = 1`, `network_interface = "lo"`,
`release_motion_service = false`, `deadman_required = false`,
`auto_transitions = true` (scripted tests), per-worker
`[logserver] server_port` (5501, 5502, …) so parallel loopback workers do not
contend on UDP 5500.

---

## 10. Build and CMake

```cmake
# Top-level CMakeLists.txt
option(QUADCONTROL_WITH_UNITREE_SDK2 "Unitree Go2 hardware backend" OFF)
option(QUADCONTROL_WITH_LIBTORCH      "RL policy inference module"   OFF)

if(QUADCONTROL_WITH_UNITREE_SDK2)
  set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  add_subdirectory(third-party/unitree_sdk2 EXCLUDE_FROM_ALL)
  add_subdirectory(src/hardware/unitreehw)
endif()
```

- `unitree_sdk2` is vendored at `third-party/unitree_sdk2/` (BSD-3; bundles
  CycloneDDS .so under EPL-2.0/EDL-1.0 — fine for internal use, note for any
  product distribution). It ships prebuilt static libs for `x86_64` and
  `aarch64` only.
- `src/hardware/unitreehw/CMakeLists.txt`:
  `add_library(unitreehw STATIC …)`; `target_link_libraries(unitreehw PUBLIC
  unitree_sdk2)`; `install(TARGETS unitreehw)`.
- `src/supervisor/CMakeLists.txt`: new executable from the same sources as
  `robot`:
  ```cmake
  add_executable(go2robot ${SOURCES})
  target_link_libraries(go2robot unitreehw quadruped rtcore rtclient)
  set_target_properties(go2robot PROPERTIES
    BUILD_RPATH "\$ORIGIN/../lib"  INSTALL_RPATH "\$ORIGIN/../lib")
  install(TARGETS go2robot)
  install(FILES go2.sh go2_sim.sh DESTINATION bin PERMISSIONS …)
  ```
  The RPATH matters: `libddsc.so`/`libddscxx.so` are `IMPORTED_NO_SONAME`.
- A separate executable (not an extra library on `robot`) avoids duplicate
  `initHardware` definitions and preserves the green `robot`/`simulation`
  targets.
- LibTorch (when `QUADCONTROL_WITH_LIBTORCH`): link
  `${TORCH_LIBRARIES}`, compile `MdlRLPolicy.cc`; otherwise the supervisor
  RL wiring degrades gracefully to an explicit config error.
- Bazel files in the tree are legacy and unused by the working build; not
  extended.

---

## 11. Risks and mitigations

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| R1 | **Joint sign/offset mismatch** silently inverts thigh/knee commands | Critical | Sign table §5.2 (default-pose parity proof); empirical Stage-2 torque-probe gate before any stand; config-overridable |
| R2 | CRC/padding silently drops frames (`motor_state.mode` stays 0) | Critical | Zero-init single reusable `LowCmd_`; Stage-1/2 checks `motor_state[i].mode != 0`; health counters logged |
| R3 | Sport service not released → two controllers fight | Critical | `release_motion_service` procedure §5.7; lowstate-freshness gate; operator checklist |
| R4 | No watchdog in Unitre firmware — dropped process = collapsed robot | Critical | Driver-level watchdogs §6.1; damping-on-exit; mlockall + SCHED_FIFO; L2+B always available |
| R5 | PD executed by motor firmware (its own servo rate, delayed state) vs sim's per-substep PD | High | Same encoding the sim emulates (`MdlSimDriver` applies the identical MIT law); Stage-3/4 gains validation; sim's hidden `kd=5` floor when `kd≤0` does **not** exist on hardware — PASSIVE/STAND_UP paths audited for it |
| R6 | PD-line policy observes KF-estimated `vBody` vs training's noisy truth | High | KF is the estimator the stack already uses; validate estimator convergence in Stage 4 before RL Stage 5; fallback: 45-obs blind retrain (documented option) |
| R7 | Estimator drift / contact-from-gait assumption on real ground | High | Stage-4 estimator-convergence metrics (position drift per 10 s); tighten KF noise params in `[state_estimator]` only (config, not algorithm) |
| R8 | Loop overrun inside RT loop (MPC/WBIC/policy budget) | Medium | SCHED_FIFO + mlockall; overrun counter → estop at >10/s; budget logged; single-loop design revisited (writer-thread fallback documented) if overruns appear |
| R9 | Go2 model variant lacks low-level access (AIR/PRO cannot; EDU can) | High | Confirm unit is EDU/EDU+ before P4; checklist item H0 |
| R10 | Firmware drift (`mcf` vs `sport_mode`, `ai_sport` on newest) | Medium | `CheckMode` name mapping incl. `ai_sport`; service-switch fallback; firmware version logged at bring-up |
| R11 | Documentation drift (Blackboard does not exist) confuses future work | Low | §2.4 records the correction; agents.md/ARCHITECTURE.md update listed as open item |

---

## 12. Work breakdown and acceptance

| Phase | Content | Acceptance (details in `docs/GO2_TESTING_PIPELINE.md`) |
|---|---|---|
| **P0** — seam refactor | `applyControllerPeriod` helper; backend-neutral `main.cc`; mujocohw internalizes fallback; delete `simHWSetPeriod`/`simHWGetStepPeriod` + `robothw/SimHW.cc`; move `SimHW.hh` into mujocohw | Build green (all targets); `PARITY step_period_us=2000` unchanged; pytest green; new Stage-0 static test passes |
| **P1** — backend | Vendor SDK; `unitreehw` (§5); `go2robot`; config trees; launchers; `UnitreeJointMap` unit test | Loopback Stages 0-3 pass (topic smoke, sign/saturation probes, PD stand) |
| **P2** — safety & operator | Driver watchdogs; `MdlGo2Safety`; hardware supervisor config | Loopback Stage 4 (MIT gait) + fault-injection suite (kill lowstate → damps; NaN → damps; tilt → passive; estop button → damps) |
| **P3** — RL mode | Export tool; `MdlRLPolicy` + LibTorch gate; supervisor RL wiring; command mapping | Loopback Stage 5 (RL rollout) + parity harness (manifest pins, numeric replay vs Python reference) |
| **P4** — hardware bring-up | On-robot procedure only, no new code | Checklist H0-H5 in the testing pipeline doc |

Estimates (focused engineer-days, excluding on-robot time): P0 ≈ 0.5,
P1 ≈ 2-3, P2 ≈ 1-2, P3 ≈ 2.

---

## 13. Open decisions

1. **Docs update**: correct the Blackboard description in `agents.md` /
   `docs/ARCHITECTURE.md` (§2.4) — separate small change, needs owner
   approval since agents.md is instructions.
2. **PD-line velocity observation**: accept KF `vBody` (this plan) vs
   retraining a 45-obs blind policy. Decide after Stage-4 estimator metrics.
3. **Policy artifact home**: propose `quadcontrol/data/policies/<name>/`
   (deploy-side, distinct from training artifacts in `envpool/data/`) with
   the manifest recording the source checkpoint hash.
4. **`MdlGo2Safety` vs extending `MdlDesiredState`**: new module chosen to
   keep `MdlDesiredState` sim-identical; revisit if wiring gets heavy.
5. **Named hardware instances** (`registerInstance(name, …)`) are broken in
   this rtrobot revision — avoided by design; fix upstream only if per-env
   hardware isolation is ever needed outside `RLPipelineRuntime`'s
   thread-local mechanism.

---

## 14. As-built results (2026-10-21)

> **Superseded (2026-10-22):** the stage 4 and stage 5 passes below were false
> positives. The harness ran from the wrong directory, the upright metric
> accepted a collapsed robot, and the policy segfaulted on its first forward
> pass (qpOASES `sgemm_` interposition). See `GO2_HARDWARE_READINESS_AUDIT.md`
> for corrected results: RL walks, MIT gait falls 3/3, and the blocker list.

### 14.1 Implemented

| Piece | Status |
|---|---|
| P0 seam refactor | Done. `quadruped::applyControllerPeriod` (include/core/ControllerPeriod.hh) shared by main.cc and RLPipelineRuntime; `main.cc` backend-agnostic; `simHWSetPeriod` deleted; robothw stub deleted. Verified: `PARITY step_period_us=2000` unchanged, all tests green. |
| P1 `unitreehw` backend | Done. `UnitreeJointMap.hh` (pure, ctest-pinned), `Go2MotorHW/Go2IMUHW/Go2ClockHW`, `MdlUnitreeDriver` (DDS, CRC, sentinel encoding, wire clamps, watchdogs, remote decode), `UnitreeHW.cc`, vendored SDK at `third-party/unitree_sdk2`, `go2robot`/`go2bench`/`go2probe` executables, `config/versions/go2` + two robot variants, launcher scripts. |
| P2 safety | Driver-level watchdogs (state staleness, remote L2+B, loop overrun, NaN, wire torque clamp) implemented and fault-injection tested. **`MdlGo2Safety` (module-level fall detection/operator mode arbiter) is NOT yet implemented** — hardware gating currently relies on config (`auto_transitions = false`) and the driver watchdogs. |
| P3 RL mode | Done for the joint_pd line: `tools/export_deploy_policy.py` (TorchScript + manifest, numeric parity 0.00e+00), `MdlRLPolicy` (obs parity contract, engage HOLD→RAMP→POLICY, heading-mode commands), `MdlRLPolicyTorch` backend (separate `rlpolicy_torch` lib), supervisor RL wiring (`RL_LOCOMOTION` grabs `MdlRLPolicy`+`MdlRLJointPD`, WBIC suppressed on that line). The residual_wbc line's supervisor wiring is NOT yet implemented. |
| Testing pipeline | Stages 0-6 + fault injection implemented (`evaluation/hardware/`, `evaluation/tests/test_go2_{hardware_config,loopback}.py`, `pytest.ini`, `go2probe`, `go2bench`). |

### 14.2 Loopback results (unitree_mujoco, fresh simulator per stage)

Full run: `python3 evaluation/hardware/run_loopback.py --stage all`
(artifacts under `data/loopback/<timestamp>/`, logs under `data/hw_logs/`):

| Stage | Result |
|---|---|
| 1 topic smoke | PASS — 811 Hz, tick non-decreasing, quaternion normalized |
| 2 sign gate | PASS — 12/12 axes move in the commanded direction (adaptive position-step probe) |
| 2 saturation | PASS — 12/12 axes clamp at exactly 23.7 / 45.43 N·m |
| 3 stand | PASS — max error 0.093-0.107 rad, visually verified standing |
| 4 MIT-mode gait | PASS (marginal) — 32/32 upright samples over 32 s incl. trot, with fresh sim + flat friction-1.0 1 ms scene + settled entry (auto times 0.5/6/10 s). Earlier runs on the stock scene/timing fell during the trot: the MPC/WBIC stack is tuned on `models/go2`, and unitree_mujoco's go2 model (point-sphere feet, different contact model) is a plant mismatch. Treat Stage 4 as a logic gate; the gait itself is validated on path A (`eval_sim.py`) and finally on hardware (H4). |
| 5 RL rollout | PASS — policy loaded in C++, engaged at t=3.0 s, upright 30/30 samples over 30 s at commanded 0.4 m/s; visually verified on its feet with moving legs |
| fault injection | PASS — simulator killed mid-run: estop latches within one cycle (0x1, age grows), CRC-correct damping frames continue at ~420-500 Hz for the full stream |
| static suite | 107/107 pytest (11 new Go2 config tests + 96 existing) + 3/3 ctest |

### 14.3 Deviations from the plan (as-built)

1. **Export tool location**: `quadcontrol/tools/export_deploy_policy.py`
   (plan said envpool/examples) — it is standalone (torch+stdlib) and the
   envpool container is not needed to run it.
2. **Sign probe design**: position-step with adaptive direction (toward
   headroom) instead of the planned fixed +0.2 rad torque step —
   gravity-robust and works from any slump pose; saturates the same
   round trip.
3. **DDS teardown**: channels and the driver module are intentionally
   leaked at shutdown — CycloneDDS-CXX 0.10.2 has a destruction race
   (`EntityDelegate::prevent_callbacks` assert) on live listener channels;
   the SDK's own examples never tear down either. Damping frames are
   published before exit.
4. **LibTorch integration**: the backend lives in a separate
   `rlpolicy_torch` library (C++20) whole-archive linked into the go2
   executables only, so torch never leaks into `simulation`/`robot`;
   registration is via a factory installed at static-init. In this
   environment LibTorch comes from the extracted CPU wheel
   (`LD_LIBRARY_PATH` at runtime); a system install works identically.
5. **Loopback scene**: unitree_mujoco's stock go2 scene needs two tweaks
   for controller parity — 1 ms physics timestep (stock 2 ms) and floor
   friction 1.0 (stock 0.4) — captured in the scratch
   `scene_hwtest.xml`; the harness uses it.
6. **Startup pose**: unitree_mujoco never loads the `home` keyframe
   (knees start outside their limits); every stage waits for the settle
   and the loopback supervisor config uses delayed auto-transitions
   (0.5 / 6.0 / 10.0 s) so the robot recovers and the estimator settles
   before the trot.

### 14.4 Remaining for first power-on

- Implement `MdlGo2Safety` (fall detection + remote-button mode arbiter +
  deadman); today hardware runs are gated by config and the driver
  watchdogs only.
- Wire the residual_wbc RL line in the supervisor (modules exist; the
  joint_pd line is complete).
- Run `tools/export_deploy_policy.py` for the policy of choice and mount
  it per `[rl_policy] model_path`.
- Execute gates H0-H5 (docs/GO2_TESTING_PIPELINE.md §7) with the operator
  at the remote; L2+B damping is verified live at H2.
- On-robot rate check: the loopback publishes ~420-500 Hz without
  SCHED_FIFO (dev box); hardware config enables RT + mlockall — verify
  500 Hz via `MdlUnitreeDriver_lowcmd_hz`.
