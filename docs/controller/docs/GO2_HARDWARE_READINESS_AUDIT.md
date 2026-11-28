# Go2 Hardware Readiness Audit

Date: 2026-10-22 (safety layer added 2026-10-29). Scope: the `unitreehw` backend, the `go2robot` / `go2bench` /
`go2probe` executables, the supervisor and RL deployment path, and the
`unitree_mujoco` loopback pipeline (`docs/GO2_TESTING_PIPELINE.md`).

## Verdict

| Question | Answer |
|---|---|
| Can the hardware code path run end to end through `unitree_mujoco` today? | **Yes.** Same `go2robot` binary, same DDS/CRC/encoding code as the real robot; only `[unitree_sdk2] domain_id/network_interface` differ. |
| Low-level layer (DDS, encoding, signs, saturation, watchdog) | **Ready for a hung (suspended) bench test (H0–H3).** All blockers resolved (B1, B4); the lowcmd rate on the target PC is the only open check (T1). |
| RL mode (joint-PD policy) | **Works in loopback** (walks 6.2 m, upright). Safety gates now on: fall detection + deadman live (B3), estop latches (B5). |
| MIT mode (ConvexMPC + WBIC) | **Loopback-clean:** full suite passes; stage 4 trots **in place** (dx ≤ 0.05 m over 30 s, w = 1.000, z ≈ 0.37 m) at a stall-free 475 Hz. |
| Safety layer (2026-10-29) | **Implemented and fault-injection-tested** (`MdlGo2Safety` fall/deadman → latched estop → damping, B3; staleness estop latches, B5; URDF parse failure fatal, B4). Three injections (roll / deadman / height) each warn, latch their estop bit and keep the robot damped. Deferred from plan §6.2: the operator mode map (B2), joint/temperature monitoring, and fall→`kPassive` (the gate damps, which is stricter). Known limit: a *frozen* transmitter repeating its last frame is indistinguishable from a live one at the SDK level; a powered-off remote is detected. `go2bench` runs the driver without the gate (bench/hung use only). |
| Ground walking on the real robot | **Safe to attempt in stages** (hung bench → hand-held stand → gantry trot) after T1. The one remaining functional gap is **B2** (operator mode arbiter): mode transitions are still scripted, the remote only provides the estop and deadman. |

## Corrections to the 2026-10-21 results

The "all stages PASS" run from 2026-10-21 (`data/loopback/20261021-092953`)
was a **false positive for stages 4 and 5.** This audit found three
compounding defects:

1. **The harness ran `go2robot` from the repo root.** Config paths are relative
   to `bin/` (`../models/go2/go2.urdf`, `../data/policies/...`), so the URDF
   failed to parse and the policy failed to load. `fatalError()` then exited
   with status 0, so the harness saw no error.
2. **The "upright" metric accepted a collapsed robot.** A Go2 lying flat on its
   belly is also level (`|w| ≈ 1`). Logs show `z = 0.117 m` and the knee pinned
   at its limit for the whole run.
3. **The RL policy segfaulted on its first forward pass.** qpOASES'
   `BLASReplacement.cpp` defines global `sgemm_`/`dgemm_`. `go2robot` exported
   them, and ELF interposition made libtorch's matrix multiply call qpOASES'
   toy implementation (gdb backtrace: `sgemm_` at `BLASReplacement.cpp:135`
   called from `at::native::cpublas::gemm`). **The policy never ran in any
   earlier loopback session.**

Fixes made in this audit (all inside `quadcontrol/`):

| Fix | File |
|---|---|
| Don't export qpOASES symbols from `go2robot` (`LINKER:--exclude-libs,libqpoases.a`); verified with `nm -D` | `src/supervisor/CMakeLists.txt` (now the version script `src/controller/go2robot.lds` on the `go2robot` target) |
| `go2probe lowstate` also subscribes to `rt/sportmodestate` and reports base position, travel and minimum height (`PROBE BASE` line) | `src/supervisor/go2probe.cc` |
| Harness runs controllers from `bin/`; new `controller_ran` check (exit code 0, full duration, no `[EE]`, URDF parsed); upright requires `z > 0.17 m`; new `base_travel` check (stage 5 requires `dx ≥ 1 m`); results keyed by stage; screenshot delays fixed (they are cumulative); fault injection added as stage 6 | `evaluation/hardware/run_loopback.py` |
| Tracking camera (`trackcom` on `base_link`) so screenshots keep the robot in frame. The harness scenes are versioned and installed into the runtime model directory (before this, `scene_hwtest.xml` existed only as a hand-edited scratch file) | `evaluation/hardware/scenes/`, `evaluation/hardware/sim_runtime.py` |

## Stage-4 root cause and fixes (2026-10-25)

**Root cause of the stage-4 falls: the ConvexMPC solve is too slow for a
real-time loop.** Measured on this dev box (Ryzen 5 4600H), horizon 18,
dtMPC 26 ms, trot workload, 300-solve bench on a quiet core:

| Phase | Mean | Share |
|---|---|---|
| `qH = 2(B_qpᵀ·S·B_qp + αI)` | 4.71 ms | 57% |
| `qg = 2·B_qpᵀ·S·(A_qp·x₀ − X_d)` | 2.46 ms | 30% |
| qpOASES `init` (108 vars / 180 cons, ~5 working-set changes) | 0.72 ms | 9% |

In the live loop the solve averaged 10.8 ms (p95 15.6) and a cold single
solve 11.8–19.8 ms, blocking the 500 Hz loop for ~450 ms of every trot
second (loop rate 293–350 Hz; per-tick work up to 35 ms). The stalls start
in the first trot second while the robot is still upright — the slowness
causes the fall, not the other way round. The QP itself is cheap: 87% of the
time is the two dense triple products that treat the *diagonal* weight
matrix `S` (234×234) as dense, computed under a project-wide
`EIGEN_DONT_VECTORIZE` (added as an estimator over-read workaround that is
not reproducible under Eigen 3.4 — ASan-verified over the full KF workload
with heap-allocated leg data). Path A never exposed this because simulated
time pauses while the solver runs.

Fixes applied (all inside `quadcontrol/`; scratch benchmarks and traces in
`/tmp/opencode/mpcbench`, `/tmp/opencode/diag4`):

| Fix | Effect | Validation |
|---|---|---|
| Diagonal-`S` in the condensed QP (`BtS = B_qpᵀ·S.diagonal().asDiagonal()` once; α added on `qH`'s diagonal) | 8.2 → 3.3 ms (scalar) | **Bit-identical forces** (0.000 N diff over 300 trot solves vs. the original dense solver) |
| Eigen SIMD enabled project-wide (CMake define and the `StateEstimators.cc` local define removed; TODO/agents.md updated) | 8.2 → 1.6 ms (with the fix above, 5.2× total) | Forces ≤0.09 N of ~294 N (float rounding); ctest 3/3; ASan clean on the estimator |
| **Async dense solve** (`cmpc_async_solve = 1`, default): the control thread stages a plain-data input and kicks a worker thread; every tick it applies the freshest published solution (≤1 control tick later, against a 26 ms hold). Synchronous path kept byte-identical behind `cmpc_async_solve = 0`; sparse path stays synchronous; mode latched per object; worker exceptions fall back to synchronous | Solve time decoupled from loop rate | Sim smoke (path A, 12 s): clean exits both modes; `mpc_Fr_des` ≈ 700 N through the trot (worker produces solutions); new log vars `mpc_solve_ms`, `mpc_solution_age_ms` |
| **Driver loop-stall monitor**: independent thread watches the `update()` gap; past `[unitree_sdk2] stall_timeout_us` (default 20 ms) it latches `kEstopOverrun` and force-publishes CRC'd damping frames every ~2 ms from its own frame buffer; new log vars `overrun_count`, `max_gap_ms` | A frozen loop can no longer leave the robot on stale torques (the old streak watchdog is frozen with the loop and never fired) | Stage 6 unchanged (estop `0x0 → 0x1`, 439 Hz all-damping stream, 0 CRC errors) |
| RL policy **warmup inference** in `MdlRLPolicy::init()` | torch's lazy first-forward (~40–56 ms of pure CPU, no syscalls) previously stalled the loop at RL-mode entry and latched the new monitor | Stage 5 restored to PASS (23/30 upright, dx 5.57 m) with **0 stall warnings** |
| Monitor **arms on the first `update()`**, not in `activate()` | The module manager's remaining bring-up (e.g. the policy load) must not count as a control stall | Stage 5 log: no spurious latch |

Post-fix loopback results (same harness, same binary as the real robot):

| Run | Stage | Result |
|---|---|---|
| `20261024-224725` | full suite | 2, 3, 4, 6 PASS; stage 4 **PASS 25/32 upright, dx 15.7 m**; stage 5 failed on the bring-up stall above (fixed same day); stage 1 hit the known flaky CycloneDDS `prevent_callbacks` exit race in `go2probe` (passes on rerun) |
| `20261024-233926` | 4 | FAIL 7/32 upright, dx 1.6 m (fell early) |
| `20261025-000122` | 4 | FAIL 18/32 upright, dx 9.8 m |
| `20261025-000157` | 4 | **PASS 25/32 upright, dx 12.0 m** |
| `20261025-001415` | full suite | 1, 2, 3, 5, 6 PASS; stage 4 FAIL 9/32 upright, dx 2.6 m (fell mid-trot). **Cumulative stage-4 record after the fixes: 2/5 passes** (upright 25/32, 7/32, 18/32, 25/32, 9/32; travel 15.7, 1.6, 9.8, 12.0, 2.6 m — every run trots with 0 stall episodes, vs. 3/3 immediate falls before) |
| `20261024-233701` | 5 (RL) | PASS 23/30 upright, dx 5.57 m, 0 stall warnings |
| `20261024-233745` | 1 | PASS (830 Hz lowstate) |

Loop timing after the fixes (measured with a `go2probe lowcmd` spy on
`rt/lowcmd`): **475 Hz during the trot** (was 293–350 Hz with 15–35 ms
stalls), 0 CRC errors, 0 stall episodes, estop never latches. The remaining
~25 Hz deficit vs. 500 Hz is the machine's timer slack without
`SCHED_FIFO`, not solver load.

### B7/B8 resolution (2026-10-25, final)

The two residual stage-4 blockers dissolved into three separate defects, all
found and fixed the same day. None of them is a controller/plant mismatch —
after the fixes the closed loop holds position to **±5 cm over a 30 s trot**
with planted feet.

**B7a — the "zero-command drift" was a standing 0.8 m/s walk command.**
`config/default/control_params.toml` seeds the gamepad at
`[desired_state] left_stick = [0.0, 0.8]` whenever no RC is attached
(`MdlDesiredState::_loadConfig` → `DesiredStateCommand` →
`ConvexMPCLocomotion`'s `_x_vel_des`). The robot was not drifting; it was
*obeying*: instrumented runs show `body_vel_cmd = +0.800` fed to the WBIC,
`est_vx = +0.7–0.9` (matching truth), MPC planning −52 N of braking that the
WBIC correctly overrode in favor of its commanded velocity, stance feet
planted (world dx/dt −0.03 m/s — no slip), steady z = 0.36 m at exactly
0.8 m/s. Every earlier "drift" measurement (1.6–15.7 m) is 0.8 m/s ×
(seconds before an estop/freeze/exit). The earlier friction/kinematics/
estimator exclusions were correct but irrelevant — the command was the
driver. Fix: `left_stick = [0.0, 0.0]` override in both Go2 robot configs
(`unitree_go2` for hardware safety — a robot must not have a standing walk
command with no remote — and `unitree_go2_loopback` so the gait stages trot
in place as designed). `config/default` keeps its training heritage.

**B7b — the supervisor's logger stalled the control loop (froze "logged"
runs).** The `locallog` thread is started by the supervisor *after*
`initHardware` pins the control loop to `[threads] main_cpuset` (CPUs 2–3
here), and threads inherit the creator's affinity. CSV write bursts on the
same two CPUs as the 500 Hz loop produced a measured **29.6 ms stall**, which
the (correctly working) loop-stall monitor latched as `kEstopOverrun` at
t ≈ 14 s — after which the robot damped and stood motionless with a fresh
`state_age`, mimicking a "frozen simulator". This is why every
instrumented run froze while harness runs (logging off) trotted cleanly, and
it invalidated the earlier instrumented experiments. Fix: `threadEnter()`
un-pins the logger to all online CPUs (`Supervisor.cc`); with logging on the
loop now shows **0 stalls** and no estop latch. This bug would have stalled
the real robot's loop the same way — logging must never share the control
CPUs.

**B7c — the vendored SDK's dispatch thread can lose a wakeup (intermittent,
real, recovered).** gdb evidence from the earlier investigation stands: the
`rlsnr` dispatch thread parks in `Cond::Wait` while the DDS receive threads
are alive, freezing `rt/lowstate` delivery to that subscriber mid-run (it
also struck `go2probe` at startup in one run: 0 frames over 32 s). The
driver now detects a silent-but-connected stream (state stale past
`stall_timeout_us` while the monitor sees a live loop) and **re-subscribes**:
a fresh channel and dispatch thread, the wedged one parked in a graveyard and
never destroyed (CycloneDDS 0.10.2 destruction race). No natural recurrence
was observed during the final validation runs, so the recovery path is
exercised by construction, not by a live trigger; the gdb reproducer from
`/tmp/opencode/diag7` remains the reference.

**B8 — stance sag under joint friction: fixed by driver feedforward.**
Unitree's model specifies `frictionloss 0.2` / `damping 0.1` per joint; the
controller compensates none of it. The driver now adds a wire-frame
friction feedforward from measured velocity (tanh-smoothed Coulomb term
`joint_friction_tau = 0.2` plus viscous `joint_friction_damping = 0.1`,
Unitree's own values; 0 disables). Result: trot height **z = 0.36–0.37 m,
rock-steady** (was ≈0.15 m crouched). Note the robot settles ~4 cm *above*
the 0.32 m command — slight over-compensation, acceptable margin, tuning
knob if it matters on hardware.

Final stage-4 evidence (`20261025-174856` full suite on the
critique-fixed build, plus three repeats at `20261025-151*-1531`): **PASS
25-26/31 upright every run, dx = −0.02…−0.05 m over 30 s** (in-place), w =
1.000 and z ≈ 0.37 m throughout the trot, 0 stall episodes, 0 resubscribes.
The full suite passes end to end (stage 5 RL walks its commanded 6.3 m at
0.4 m/s; stage 6 latches the estop on a synchronized plant kill and keeps
a 446 Hz CRC-clean damping stream).

![trot in place a](img/go2_audit/stage4_trot_inplace_a.png)

![trot in place c](img/go2_audit/stage4_trot_inplace_c.png)

![rl walk final](img/go2_audit/stage5_rl_walk_final.png)

## Loopback results (unitree_mujoco, C++ simulator, DDS domain 1 on `lo`)

Baseline from 2026-10-22, **before** the 2026-10-25 stage-4 fixes (see the
root-cause section above for the post-fix runs).

Artifacts: `data/loopback/20261022-170156` (full run),
`20261022-170546` (stage 5), `20261022-170803` (stage 3),
`20261022-170415` and `20261022-170451` (stage 4 repeats).

| Stage | Result | Evidence |
|---|---|---|
| 1 Topic smoke | PASS | `rt/lowstate` 843 Hz, tick non-decreasing, quaternion norm 1.0000, joints finite |
| 2 Sign gate | PASS | 12/12 axes move in the commanded direction through encode → physics → decode |
| 2b Saturation | PASS | 12/12 axes clamp at 23.7 / 23.7 / 45.43 N·m |
| 3 Bench stand | PASS | max joint error 0.107 rad; base held at **z = 0.340 m** for the whole hold (`stage3_height_probe.log`) |
| 4 MIT gait (MPC + WBIC) | **FAIL, 3/3 runs** | Stands in BALANCE_STAND, falls within seconds of trot onset. Upright samples 10/32, 5/32, 8/32; `z_min` 0.019 / 0.015 / 0.049 m |
| 5 RL rollout (joint-PD) | PASS | Engages at t = 3.0 s; **dx = 5.57 m** in ≈19 s (≈0.29 m/s against a 0.4 m/s command); 23/30 samples upright (the rest are the pre-engage slump and the post-exit collapse); walking height ≈0.20 m; drifts −0.75 m in y |
| 6 Fault injection | PASS | Simulator killed at t = 6 s: estop `0x0 → 0x1` within one 1 s sample; 6018/6018 frames CRC-correct and sentinel-encoded damping |

Lowcmd rate on this dev box: ≈430 Hz instead of 500 Hz (no `SCHED_FIFO`
without rtprio/`CAP_SYS_NICE`). The overrun watchdog did not trip because it
needs 10 consecutive periods longer than 3 ms.

### Screenshots (3D viewport of the unitree_mujoco viewer, tracking camera)

Uncontrolled start state (full viewer window). `qpos0` puts the knees outside
their limits, so the robot starts collapsed:

![viewer](img/go2_audit/sim_viewer_uncontrolled_full.png)

Stages 2–3, low-level path (`go2bench`):

![low level](img/go2_audit/stage2_3_lowlevel.png)

Stage 4, MIT mode. Stands, then falls once the trot starts:

![mit gait](img/go2_audit/stage4_mit_gait.png)

Stage 5, RL mode. Upright and stepping; leg poses differ in every frame (all
frames have distinct MD5s). The tracking camera keeps the robot centered, so
the 5.6 m of travel shows up in `stage5_probe.log`, not in the image:

![rl walk](img/go2_audit/stage5_rl_walk.png)

## Code-quality review (2026-10-25)

An independent review of the session's changes produced one critical and
~20 major findings; all were addressed the same day:

- **Critical — LogServer use-after-free at shutdown** (`MdlUnitreeDriver`,
  `MdlRLPolicy`): the `findModule` revalidation guard that every other
  module uses is now applied in both unregister paths.
- **Real-time thread hygiene**: the MPC async worker, the driver stall
  monitor and the supervisor's logger thread all inherited the control
  thread's `SCHED_FIFO 98` + control-cpuset affinity; each now demotes
  itself to `SCHED_OTHER` across all CPUs at startup (the same class of
  bug as the logger-affinity stall in B7b). libtorch's thread pools are
  pinned to one thread before the first forward.
- **Safety gaps**: the motion-service release now gates on the RPC return
  codes (a failed `CheckMode` is no longer "released"); the driver monitor
  publishes a 100 ms damping keep-alive between `activate()` and the first
  `update()`; the async MPC path got an episode generation counter
  (`initialize()` discards staged/in-flight solves), a worker-hang watchdog
  (degrades to synchronous after ~8 stale MPC periods), and race-free
  robot-parameter snapshots in the solve input.
- **Robustness**: the harness runs each stage in isolation (a harness error
  fails that stage, reaps its children, and still writes the results file,
  incrementally), stage 6 synchronizes the fault-injection kill on the
  bench's own clock (line-buffered), and the damping-stream check now
  asserts rate and continuity, not just CRC; the supervisor logger unlinks
  stale CSVs, uses atomic flags, and registers the RL policy's variables
  at `init()` (82 variables now, was 78 + 4 missing).
- Solver cleanup: the dense QP's diagonal weight matrix is stored as a
  vector (drops a 340 KB alloc/fill per solve); the worker is created in
  the constructor; the solution-age diagnostic reports −1 before the first
  solve.

## Static audit findings

Verdicts: **OK** = implemented and matches the SDK contract; **GAP** = missing;
**BUG** = wrong behaviour.

### Driver / wire layer (`src/hardware/unitreehw`)

| # | Item | Verdict | Evidence |
|---|---|---|---|
| D1 | LowCmd frame: head `FE EF`, `level_flag 0xFF`, all 20 slots initialised to `PosStopF`/`VelStopF`, `kp = kd = tau = 0` | OK | `MdlUnitreeDriver.cc:285-300` |
| D2 | CRC32 over `(sizeof>>2)-1` words on a value-initialised struct | OK | `MdlUnitreeDriver.cc:302-307`; 6018/6018 CRCs verified by the independent `go2probe lowcmd` |
| D3 | NaN/Inf guard on every command field → damping | OK | `UnitreeJointMap.hh:122-124` |
| D4 | Joint map, signs `[1,-1,-1]×4`, per-joint wire limits | OK | ctest `test_unitree_joint_map`, stage 2 sign gate |
| D5 | Wire-side torque clamp | OK | stage 2b |
| D6 | LowState staleness → damping | OK, but **auto-clearing** | `MdlUnitreeDriver.cc:196-199`: when state returns, control resumes the *current* command immediately, without a re-ramp. Verified only while the plant stays dead (stage 6) |
| D7 | Remote L2+B estop latched until restart | OK | `:200-205`; `clearLatchedEstop()` has no callers |
| D8 | Loop-overrun watchdog | Weak | Needs 11 consecutive periods > 3 ms (`:181-189`). A loop that steadily runs at 430 Hz never trips it |
| D9 | **Motion-service release ignores `CheckMode()`'s return code** | **BUG (blocker B1)** | `:404-408`: if the RPC times out or fails, `name` stays empty and the driver logs "motion service released", then starts streaming against the still-active on-board controller |
| D10 | Wait for fresh state + battery check before release | OK | `:125-131`, `:364-391`. `soc == 0` (no BMS data) skips the check silently |
| D11 | Publishing is driven by the module loop (`update()`), with no independent writer thread | GAP | If the main thread stalls, no damping is published; the firmware behaviour with no `rt/lowcmd` is undocumented |
| D12 | Shutdown damping: 150 frames ≈ 0.3 s | OK | `UnitreeHW.cc:134` |
| D13 | `controller_dt` must be 0.002 s, else fatal | OK | `UnitreeHW.cc:101-107` |
| D14 | Any `fatalError()` exits with **status 0** and stops the damping stream; after release that leaves the robot limp | Hazard | `rtcore` `poweroff()` → `exit(0)`. Acceptable while the robot is lying or hung; dangerous while it is standing |

### Supervisor / safety (`src/supervisor`, config)

| # | Item | Verdict | Evidence |
|---|---|---|---|
| S1 | Real-robot config: `auto_transitions = false`, `exit_time = -1`, domain 0, `release_motion_service = true`, `lock_memory = true`, `min_soc = 20` | OK | `config/robots/unitree_go2/overrides.toml` |
| S2 | **No runtime mode switching.** With `auto_transitions = false` the only way to set `control_mode` is the `-c` string at launch, and nothing (remote or otherwise) changes it afterwards | **GAP (blocker B2)** | `Supervisor.cc` is the only `setControlMode` caller. Launching with `control_mode = 4` goes **straight from PASSIVE to LOCOMOTION**: base `checkTransition()` returns `modeToState(control_mode)` from any state |
| S3 | Fall detection | **OK (B3, resolved 2026-10-29)** | `MdlGo2Safety.cc` (roll/pitch/height + non-finite estimate → latched estop → damping). `SupervisorStates.cc`'s `locomotionSafe()` pass-through remains but is no longer the safety path |
| S4 | `[go2_safety]` limits are enforced | **OK (B3)** | `fall_roll/fall_pitch/fall_height/deadman_required` read by `MdlGo2Safety::init()`; `max_vx/vy/wz` by `MdlRLPolicy.cc` |
| S5 | Deadman | **OK (B3)** | Non-passive modes require a live remote with R1 held (`MdlGo2Safety.cc`); see the frozen-transmitter limit in the verdict table |
| S6 | Missing or invalid URDF is fatal | **OK (B4, resolved 2026-10-29)** | `ParseURDFtoQuadruped.h` reports parse success explicitly (and refuses the uninitialized fallback model); the two live call sites `fatalError` on failure |
| S7 | Relative config paths depend on the working directory | Hazard | Launch only through `bin/go2.sh` (it `cd`s into `bin/`) |

### RL path (`MdlRLPolicy`)

| # | Item | Verdict | Evidence |
|---|---|---|---|
| R1 | Exported policy matches eager PyTorch exactly (0.00e+00 over 200 observations) | OK | `tools/export_deploy_policy.py` |
| R2 | Policy runs in C++ | OK **after this audit's link fix** | stage 5 |
| R3 | Missing model → fatal at init (before any non-damping command) | OK | `MdlRLPolicy.cc:79` (see D14 for what exit means on hardware) |
| R4 | Backend failure → hold last action | OK | `MdlRLPolicy.cc:345` |
| R5 | Engage from the lying pose: HOLD 1 s → RAMP 2 s to the default pose at `kp = 20` | Works in sim | Aggressive for a first hardware stand; use `go2bench stand` (kp ramp) first |
| R6 | Tracking: ≈0.29 m/s against 0.4 m/s commanded, walks crouched (≈0.20 m), lateral drift | Note | Plant-model gap, or obs/estimator parity. Check with the H4 velocity log |
| R7 | The residual-WBC RL line is not wired in the supervisor | GAP | `MdlRLPolicy` fatals on `line != joint_pd` |

### Real-time

| # | Item | Verdict |
|---|---|---|
| T1 | `SCHED_FIFO` + affinity from `[threads]`; failure is only a warning | Partial: on the robot PC, verify that `go2robot` gets rtprio (`ulimit -r` / `CAP_SYS_NICE`) and that `MdlUnitreeDriver_lowcmd_hz` ≈ 500 |
| T2 | Clock: `steady_clock` + `NanoTimer` absolute deadlines | OK |
| T3 | 1-step command latency (LegController order 11 applies the previous cycle's WBIC output) | Known and inherited; 2 ms |

## Blockers

**Before the first hung (suspended) power-on, gates H0–H3: clear.**

- **B1 — RESOLVED 2026-10-25** (code-quality review): `releaseMotionService_()`
  now gates on the RPC return codes; only `ret == 0 && name.empty()` counts
  as released, a failed `CheckMode`/`ReleaseMode` warns and retries, and the
  pre-existing fatal path is reachable after the retries.
- **B4 — RESOLVED 2026-10-29.** `ParseURDFtoQuadruped` now reports success
  through an explicit flag (its fallback model is empty/uninitialized and
  was silently accepted before — the 2026-10-21 false positive); the two
  live call sites (`MdlLegController`, `MdlStateEstimator`) call
  `fatalError` on a failed parse or a parser exception and refuse to run.
  (The legacy `QuadrupedSingleton` path ignores the flag; it has no in-tree
  caller.)
- Still to verify on the target: the lowcmd rate with RT priority (T1).
  `go2bench` only, no `go2robot` yet.

**Before the first ground stand or walk, gates H4–H5:**

- **B2** Operator mode arbiter: remote buttons → PASSIVE / STAND_UP /
  BALANCE_STAND / RL_LOCOMOTION, with legal transitions only (no PASSIVE →
  LOCOMOTION jump). **The one open blocker**; the remote currently gives
  the estop (L2+B) and the deadman (R1) only.
- **B3 — RESOLVED 2026-10-29.** `MdlGo2Safety` (order 9900, plan §6.2):
  once the robot has been upright 0.5 s, `|roll| > fall_roll`,
  `|pitch| > fall_pitch` or `z < fall_height` latches the driver estop
  (`kEstopFall`) → damping; with `deadman_required`, any non-passive mode
  requires the operator's R1 held (`kEstopRemote` otherwise). Verified by
  the stage-7 fault injection (tiny roll limit → warning, estop `0x8`
  latched and staying latched, robot damps down).
- **B5 — RESOLVED 2026-10-29.** A fresh→stale state transition now
  **latches** `kEstopStateStale`: when the stream returns the commands do
  not resume by themselves. The bring-up window (no state yet) keeps
  auto-clearing — that is startup, not a lost stream. Re-arm is explicit
  (`clearLatchedEstop()`; process restart today, an operator action once
  B2 lands). Stage 6 exercises the latch direction (plant killed → estop
  stays nonzero). The recovery direction -- bit survives the stream coming
  back -- is not yet exercised by any stage.
- **B6 — RESOLVED 2026-10-25.** The stage-4 falls were caused by the
  ConvexMPC solve blocking the 500 Hz loop (see the root-cause section
  above); the diagonal-`S`/SIMD/async-solve fixes and the loop-stall monitor
  resolved it. Stage 4 trots with zero loop stalls in every attempt.
- **B7 — RESOLVED 2026-10-25.** The "zero-command drift" was a standing
  0.8 m/s walk command seeded by `config/default` (`[desired_state]
  left_stick`), compounded by a logger-affinity loop stall that latched the
  estop on instrumented runs, plus the intermittent SDK dispatch-thread
  wakeup loss (recovery in place). See the B7/B8 resolution section. Stage 4
  now trots in place (dx ≤ 0.05 m over 30 s).
- **B8 — RESOLVED 2026-10-25.** Joint-friction feedforward in the driver
  (`joint_friction_tau`/`joint_friction_damping`, Unitree's model values):
  stance height 0.36–0.37 m steady (was ≈0.15 m sagged).
- Recommended: a non-zero exit status for `fatalError` (D14) so launch
  scripts and harnesses notice. (D11, the independent damping writer, was
  implemented 2026-10-25 as the loop-stall monitor.)

## How to reproduce

Everything builds and runs in the dev container (`make docker-up`). The
`unitree_mujoco` simulator is the unmodified upstream submodule at
`third-party/unitree_mujoco` (`1eb6642`, go2 model only), built with Bazel
through the overlay `bazel/unitree_mujoco.BUILD`
(`@unitree_mujoco//:unitree_mujoco`). Its MuJoCo is **3.11.0**, the one
MuJoCo of the build (`@mujoco`, built from source); the loopback plant
therefore changed from the system MuJoCo 3.4.1 of the pre-monorepo runs.
The `simulate` UI comes from the same 3.11.0 archive
(`bazel/mujoco_simulate.BUILD`); yaml-cpp and Boost.program_options come
from the Bazel Central Registry, GLFW from the dev image. Nothing is
written into the submodule and there is no scratch prefix.

```bash
make loopback          # builds the simulator + go2 binaries, runs stages 1-7
cat data/loopback/<timestamp>/RESULTS.txt
```

`make loopback` is `make go2` plus, in the container:

```bash
bazel build @unitree_mujoco//:unitree_mujoco
python3 evaluation/hardware/run_loopback.py --stage all   # or --stage 5
```

The runner builds/locates the simulator itself and prepares a runtime
directory under the gitignored `data/loopback/sim/`
(`evaluation/hardware/sim_runtime.py`): `bin/unitree_mujoco` (copy of the
Bazel binary), `lib/` (DDS libraries; runpath `$ORIGIN/../lib`),
`config.yaml` (domain 1, interface `lo`, absolute scene path), and `model/`
with the submodule's `go2.xml` + `assets` (symlinks), the harness scenes
from `evaluation/hardware/scenes/` and the generated `go2_track.xml`
(`go2.xml` plus a `trackcom` camera on `base_link`). It starts its own Xvfb
on a free display (`--display :N` uses an existing one); screenshots need
ImageMagick's `import` and are skipped when it is absent.

Stage 5 needs the exported deploy policy at
`src/controller/data/policies/rudin_v1_seed1/` (gitignored), from the
rsl_rl checkpoint the pipeline was tuned on:

```bash
docker exec -w /app/src/controller ula-dev python3 tools/export_deploy_policy.py \
  --checkpoint /ws/envpool/data/rudin_unitree/v1_seed1/model_1500.pt \
  --line joint_pd --output data/policies/rudin_v1_seed1/
```

Stage 4 (MIT mode) trots in place; stage 5 (RL) walks forward 6+ m at its
commanded 0.4 m/s. Both are timing-sensitive: with another heavy job on the
box the plant and the 500 Hz control loop jitter, and stage 5 can dip to the
0.15 m fall-height limit mid-walk and latch its estop. Enable controller-side
CSV logging with
`-c '[supervisor.log]\nenable = true'` (writes `data/current/logs_go2.csv`;
the logger runs unpinned from the control CPUs).
