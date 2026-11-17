> **ARCHIVED — 2026-08-25.** Complete: the RL locomotion supervisor state and module refactor described here are implemented in src/core/RLPipelineRuntime.cc.
> Kept for provenance. Not current guidance; see `docs/RL_ONLY_BASELINE_PLAN.md` and `docs/OPEN_ITEMS.md`.

# RL Locomotion Refactor Plan

This plan covers adding an RL locomotion supervisor state and refactoring the
EnvPool Mujoco controller helpers into quadcontrol-style modules. The goal is
cleaner interfaces and module ownership without changing control math.

## Goals
- Add a new supervisor state for RL locomotion that is compatible with the
  existing ControlMode and Supervisor architecture.
- Convert `legged_gait_scheduler.h` and `footstep_planner.h` into modules
  `MdlCtGaitScheduler` and `MdlFootstepPlanner` with clear inputs/outputs.
- Simplify interfaces in `mbc_interface.h` so it uses the new modules and
  explicit data structs instead of raw action vectors.
- Keep math and control behavior unchanged; only move code and adjust wiring.
- Update Bazel build rules under `envpool/envpool/mujoco` to include new files.
- Move envpool off legged-sim by using quadcontrol controller/estimator code
  directly (no IPC).

## Non-Goals
- No algorithm changes (no changes to gait math, WBC logic, or footstep math).
- No changes to rtrobot or external third-party code.
- No broad architecture rewrite beyond the modules listed here.
- No in-process use of quadcontrol modules (no `MdlSimDriver`, no `rtcore`
  module manager). Use quadcontrol math/controllers directly inside envpool.

## Current State Summary
- `mbc_interface.h` owns `LeggedGaitScheduler` and `FootstepPlanner` directly
  and feeds them raw action vectors.
- `legged_gait_scheduler.h` owns swing trajectories and phases.
- `footstep_planner.h` uses scheduler-owned trajectories and reads action
  offsets from the action vector.
- Supervisor states are limited to PASSIVE, STAND_UP, BALANCE_STAND,
  and LOCOMOTION.
- Bazel `envpool/envpool/mujoco/BUILD` includes the planner/scheduler headers
  directly and references a missing `rl_gait.h`.
- Envpool currently depends on legged-sim headers/classes (FSM, RobotRunner,
  EmbeddedController, etc.) which must be removed.

## Proposed Changes

### 1) New Supervisor State: RL Locomotion
- Add a new enum entry in `ControlMode` and `SupervisorStateName`:
  - `ControlMode::kRlLocomotion` (assign a new numeric value, e.g. 5).
  - `SupervisorStateName::RL_LOCOMOTION`.
- Implement `RLLocomotionState` in `SupervisorStates.hh/.cc`.
  - `useWbc()` true; `useMpc()` false (per current RL implementation).
  - `onEnter()` initializes RL locomotion buffers and resets gait if needed.
  - `run()` updates Blackboard locomotion targets based on RL inputs.
  - `checkTransition()` mirrors `LocomotionState` unless a separate rule is
    required.
- Update mappings in `SupervisorState::modeToState()` and
  `SupervisorState::stateToMode()`.
- Update `Supervisor` module ownership for the new state (grab/release).
- Extend logging config if we want the new state logged explicitly.

### 2) New Module: `MdlCtGaitScheduler`
- Move `ContinuousTimeGait` and `LeggedGaitScheduler` into a new module.
- Add clear data contracts:
  - Input: `GaitSchedulerCommand` (phase_delta, optional pattern override,
    reset flag).
  - Output: `GaitState` (contact_state, contact_phase, swing_phase, phase,
    cycle_time, delta_theta).
- Make the scheduler module the sole owner of gait phase state.
- Keep math identical; only relocate code and rename types.

### 3) New Module: `MdlFootstepPlanner`
- Move `FootstepPlanner` logic into a module with explicit inputs.
- Remove direct access to the raw action vector. Replace with a small, typed
  input struct (e.g. per-leg xy offsets and desired velocity/yaw).
- Own the swing trajectories inside this module instead of inside the
  scheduler, so the planner is self-contained and the scheduler only provides
  phase/contact information.
- Output:
  - Write `LocomotionCtrlData` foot targets (p/v/a) and Fr_des if needed.
  - Return `avg_foot_des_z` or a `FootstepPlanResult` used for body height
    filtering in `mbc_interface.h`.

### 4) `mbc_interface.h` Refactor
- Replace direct scheduler/planner ownership with the new modules.
- Build a typed `GaitSchedulerCommand` and `FootstepPlanInput` from:
  - action vector (residuals and phase delta)
  - state estimator output and leg controller data
  - desired velocity/yaw and control params
- Keep the existing command mapping and filtering behavior; only move the
  footstep math into the module.
- Add an RL locomotion mode setter that uses the new supervisor state value.

### 5) Envpool Option A (Controllers + Estimator Only)
Goal: Use quadcontrol math/controllers directly inside envpool with the existing
envpool MuJoCo loop. No IPC and no `rtcore::ModuleManager`.

#### 5.1 Bazel wiring via symlinked quadcontrol
- Keep the symlink `envpool/envpool/mujoco/quadcontrol` pointing at the repo.
- Add a minimal `quadcontrol/BUILD.bazel` (under the symlink) to expose
  a `quadcontrol_ctrl` library with only the required sources:
  - Headers:
    - `include/controllers/**`
    - `include/dynamics/**`
    - `include/math/**`
    - `include/types/**`
    - `include/utilities/**`
    - `include/parameters/**`
    - `include/control/**`
    - `include/estimators/**`
  - Sources:
    - `src/controllers/**`
    - `src/dynamics/**`
    - `src/math/**`
    - `src/utilities/**`
    - `src/estimators/**`
- Avoid anything under `src/modules/**`, `src/hardware/**`, `rtcore`, or
  `rtrobot` to keep this a math/algorithm-only dependency.

#### 5.2 Update envpool Bazel target
- In `envpool/envpool/mujoco/BUILD`:
  - Remove all `legged-sim/**` globs and include paths.
  - Add a dependency on `//envpool/envpool/mujoco/quadcontrol:quadcontrol_ctrl`.
  - Keep `mbc_interface.h`, `footstep_planner.h`, `legged_gait_scheduler.h`,
    and envpool gym headers in the target.

#### 5.3 Update includes and types
- Replace legged-sim headers with quadcontrol paths:
  - `Controllers/LegController.h` -> `controllers/LegController.h`
  - `Controllers/WBC_Ctrl/...` -> `controllers/wbc/WBC_Ctrl/...`
  - `FSM/ControlFSMData.h`, `RobotRunner.h`, `RobotController.h`,
    `EmbeddedController.hpp`, `Utilities/RobotCommands.h` -> remove
    (use quadcontrol data types instead).
- Keep the RL gait/footstep modules in envpool as thin wrappers around
  the existing math.

#### 5.4 Estimator bridge with switch
- Implement an envpool-side estimator bridge (new file or within
  `mbc_interface.h`) that owns:
  - `StateEstimatorContainer<double>`
  - `StateEstimatorData<double>`
  - `StateEstimate<float>` (output)
- Provide two modes:
  - **imu**: fill `ImuMeasurement` + leg kinematics and run the estimator.
  - **cheater**: use MuJoCo state to directly fill estimator outputs.
- Expose `estimator_mode` in envpool config with values `imu` or `cheater`.

#### 5.5 Locomotion/WBC in envpool
- Use quadcontrol’s `LocomotionCtrl` directly (no `MdlWBIC` module).
- Build a local `WbcContext`:
  - `state_est` from the estimator bridge
  - `leg_controller` from a local `LegController` instance
  - `user_params` from quadcontrol `MIT_UserParameters` (load from envpool
    config or reuse existing TOML parsing logic if available).
- Keep the action->locomotion mapping exactly as current.

#### 5.6 Model paths
- Point Mujoco XML loading to quadcontrol models:
  - `quadcontrol/models/demir_1/scene.xml`
- Make the path configurable in envpool config (recommended), with the
  quadcontrol model as default.

### 6) Bazel Updates (envpool/mujoco)
- Remove stale `rl_gait.h` entry (already missing).
- Ensure new quadcontrol dependency target is wired as above.

## Integration Details
- Where the new modules live:
  - Preferred: keep the new modules under the envpool Bazel workspace so the
    build can see them without external repositories.
  - If we want them under `quadcontrol/include/modules` +
    `quadcontrol/src/modules`, Bazel will need a `local_repository` (or
    similar) in `quadcontrol/envpool/WORKSPACE` because `../include/...`
    paths are outside the workspace and will not compile directly.
- Data flow in RL locomotion:
  - RL action -> `mbc_interface` -> `MdlCtGaitScheduler` +
    `MdlFootstepPlanner` -> `LocomotionCtrlData` -> WBC.
- Estimator flow (Option A):
  - MuJoCo state -> estimator bridge (imu/cheater) -> `StateEstimate`
    used by WBC and observation vector.

## Tests / Verification
- Build envpool Bazel target `//envpool/envpool/mujoco:mujoco_gym_env`.
- Run a short sim episode to confirm the new RL locomotion mode produces
  identical foot commands for a fixed action trace.
- Optional: add a quick smoke test that checks `GaitState` outputs are stable
  across a phase wrap.
- Estimator checks:
  - Verify estimator outputs (rpy, vBody) are finite and stable in both modes.
  - Confirm contact phase override works when gait scheduler publishes it.

## Open Questions
1) Should RL locomotion use MPC at all, or only WBC + footstep planner?
- No MPC. Keep WBC-only per current implementation.
2) Where should the new modules live if envpool Bazel needs to compile them?
- Prefer inside the envpool workspace; if we move them to quadcontrol modules,
  add a Bazel `local_repository` in `quadcontrol/envpool/WORKSPACE`.
3) Do we want RL locomotion to be a separate Supervisor state or a variant of
   LOCOMOTION with a mode flag?
- Separate supervisor state.
4) Should the body height filter stay in `mbc_interface.h` or move into the
   new footstep planner module?
- Keep in `mbc_interface.h` for minimal change unless we need it elsewhere.
5) Estimator mode default?
 - Keep a switch; default can be `cheater` for stability unless specified.

## Proposed Sequence (Minimal Change)
1) Add the new ControlMode and Supervisor state (no behavior change yet).
2) Implement `MdlCtGaitScheduler` with the existing scheduler math.
3) Implement `MdlFootstepPlanner` with the existing planner math.
4) Update `mbc_interface.h` to use the new modules and typed inputs.
5) Add estimator bridge and switchable mode (imu/cheater).
6) Update Bazel BUILD to use quadcontrol controller/estimator target.
7) Build and run a small envpool sim to verify behavior.
-- NOTE also make sure the current code is unchanged and they don't use MdlCtGaitScheudler and MdlFootstepPlanner
