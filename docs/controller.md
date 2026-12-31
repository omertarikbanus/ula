# Controller

Trace a sensor sample to a joint command and find the settings to change.
After [building the simulator](getting-started.md), run this from the repository root:

```bash
make docker-exec-run RUN_CMD="cd src/controller/bin && ./sim.sh -c 'simulation.headless = true'"
```

Expect a scripted stand-up, balance and walk, with CSV telemetry in
`src/controller/data/current/logs.csv`. WBIC means whole-body impulse control;
MPC means model predictive control.

`rtrobot` runs modules and provides the hardware interfaces, clock and logging. `MotorHW` and
`IMUHW` present the same interface to the controller whether the plant is in-process MuJoCo or
the Go2 DDS driver. The Go2 and standard EnvPool configs use a 2 ms controller period; the
physics step is separate. The native supervisor coordinates `PASSIVE`, `STAND_UP`, `BALANCE_STAND`,
`LOCOMOTION` and `RL_LOCOMOTION`. It enables the modules for the requested behavior. Data passes
through module outputs and direct interfaces: read the runtime and module order before assuming
a value is available in the same tick.

| Path | Order and responsibilities |
|---|---|
| Native sensing | Control parameters → leg controller (read joints / apply prior commands) → state estimator → operator snapshot. |
| Native MPC gait | Desired-state input → `MdlConvexMPC` (schedule, footsteps, body/force targets) → `MdlWBIC` → leg commands. |
| Native Go2 joint PD | State estimate → `MdlRLPolicy` → `MdlRLJointPD`; the safety module runs before the actuator driver. |
| EnvPool WBC | Parameters → `MdlRLCommandSource` → continuous gait schedule → footstep planner → `MdlRLLocomotionState` → WBIC → leg controller → plant → estimator. |
| EnvPool PD | Parameters and command source → joint PD → leg controller → plant → estimator. |

Native ordering is in `ModuleConfig.hh`; EnvPool has its own ordering in `RLPipelineRuntime.cc`.
EnvPool holds the action over multiple controller ticks, reconstructs the behavior modules on
episode reset and primes the controller before returning observations. Native output reaches the
actuator via the leg controller's next update. Stand-up commands come from `MdlStandUp`.

## Estimation and control

- `MdlStateEstimator` reads IMU and leg kinematics. The orientation is the IMU's, in the IMU's
  world frame; the linear position/velocity Kalman filter (one 6-state filter per axis) uses IMU
  acceleration and foot kinematics with contact-dependent trust. `[state_estimator] state_source`
  selects `estimator`, `truth` or `noisy_truth` where simulator state is available; Go2 uses
  `estimator`. A simulation with noisy truth is not a test of the hardware estimator.
- The leg kinematics and joint commands (`include/control/core/leg.hh`) and the state estimate
  (`base_state.hh`) are plain functions that also compile for the GPU; `MdlLegController` and
  `MdlStateEstimator` hold the state and call them. A number that is not finite, in a reading or a
  command, gives a zero motor command; the Go2 driver damps the joint then. The state filter skips
  such a tick, and the Go2 driver drops a frame with such a reading as a whole.
- `contact_observer_enable` turns on `MomentumContactObserver`, which estimates reaction forces
  and contact probabilities. While the deployed joint-PD policy walks, no gait schedule tells which
  feet stand: with the observer the filter trusts each foot by its contact probability, without it
  none, and the speed drifts. In the other modes `kf_use_contact_probability` opts the probabilities
  into the filter's foot trust. Both are off in the shared defaults; the loopback profile turns the
  observer on.
- Separately, `contact_consistent_estimator_enable` enables `MdlWBIC`'s generalized-momentum
  disturbance observer (CASE 2024). It uses measured joint torques and the floating-base model.
  It estimates per-leg forces; the optional stacked solve separates foot reactions and a body
  disturbance using scheduled contacts (`force_observer.hh`). It uses block-eliminated
  positive-definite Cholesky solves in the controller's precision and drops near-singular legs
  whose Jacobian volume ratio is at or below `0.005` (`legIsSingular`). The force output is filtered;
  the body estimate has an additional moving average. This path does not select WBIC stance
  contacts. The policy contact flags change the policy input only. `foot_force_source` selects the
  foot force of the bump reflex and the estimated contact flags: `per_leg` (default) or
  `foot_body`, which turns the stacked solve on. In a tick with a non-finite state or joint torque
  the estimator is skipped and the forces are zero.
- The control model's `sphere_foot` selects the sphere's lowest point along world down vs. a
  shank-aligned offset from the foot joint. It changes control/estimator kinematics, not the
  MuJoCo collision geometry. The shared EnvPool config leaves it off.
- Convex MPC predicts body motion over a horizon and solves for stance forces under the gait and
  friction constraints. It supplies body, contact-force and swing-foot references to WBIC.
  `cmpc_async_solve = 1` makes the dense solve asynchronous; the control thread uses the latest
  result and can fall back to a synchronous solve. Log `mpc_solve_ms` and `mpc_solution_age_ms`
  when diagnosing deadlines. The 0.30 m relative foot-placement clamp is implemented separately
  in the MPC and RL planners.
- The residual controller uses the policy's task-space targets in place of MPC's force plan.
  Its continuous gait scheduler advances by the policy-selected phase increment, and its footstep
  planner combines velocity-based placement with the policy's offsets. WBIC uses kinematic tasks
  for body and swing feet, stance constraints and floating-base dynamics to form joint commands.
  The leg controller applies joint feedback and enforces torque bounds; the Go2 driver repeats
  the torque check on the wire using fresher state.
- The dynamics, WBIC and the momentum observer are `dynamics.hh`, `whole_body.hh`, `friction_qp.hh`
  and `force_observer.hh` in `include/control/core/`, for CPU and GPU; `MdlWBIC` calls them for the
  MPC, standing and the policy. `MomentumContactObserver` (in double precision) and the simulator's
  drawing use the same dynamics. On the CPU the quadratic program is solved in double precision. If a
  solve fails or gives a non-finite number, `MdlWBIC::hasValidCommand()` is false and the leg
  controller sends zero commands.
- The maths from the policy's action to the foot and body targets is in `include/control/core/`
  (`action.hh`, `gait.hh`, `footsteps.hh`, `swing.hh`, `body_targets.hh`), as plain functions that
  also compile for the GPU. `MdlRLCommandSource`, `MdlCtGaitScheduler`, `MdlFootstepPlanner` and
  `MdlRLLocomotionState` hold the configuration and state and call them; the MPC's swing curve
  (`FootSwingTrajectory`) is the same function.
- The footstep planner has two options (`[footstep_planner]`):
  - `follow_ground`, on in `envpool.toml`: the trunk's height and the footholds count from the stance
    feet, using joint angles and IMU attitude only, and follow their slope. With it off they count from the
    world's z = 0. The controller then folds the legs in the air after an upward kick, and the reach limit
    pulls every foothold under its hip, whatever the policy asks for.
  - `bump_reflex` swings all feet at least 21 cm high for 2 s after a front foot in swing is pushed
    back by more than 60 N and by more than it is pushed up, as by the face of a step. Leg forces come
    from the disturbance estimator. It stays off while the trunk points down more than 6°.

## Configuration and logging

`src/controller/config/default/list.toml` includes shared parameters, supervisor, communications
and logging. The native launchers select a version (`versions/sim` or `versions/go2`) and a robot
profile under `config/robots/`; the process reads `list.toml`, `versionlist.toml`, `robotlist.toml`,
then the `-c` string. Later entries override earlier ones. EnvPool reads `sim_config_path`
(`envpool.toml` includes shared parameters and `simulation.toml`), then `sim_config_overlay`;
training configs include and override the base. Use `evaluation/parity_check.py` when checking
shared parameters across the native and EnvPool runtimes.

Logging uses the rtrobot `LogServer`/`LogClient`, with variables named by module. Native CSV
logging is controlled by `[supervisor.log]`; check `file_name` in the selected config for the
output. EnvPool local logging, when enabled, writes env 0 to `/app/data/current/logs.csv`;
training and vectorized survival evaluation disable it. Overlay `[logserver] enabled = false`
for long diagnostic rollouts that do not need CSV (see [open logging issue](open-issues.md#training-and-environments)).

## Common errors

- **An override has no effect:** check the selected profile and include order. Native `-c`
  accepts TOML text; EnvPool uses `sim_config_overlay`.
- **Simulation and hardware estimates differ:** check `state_source` and the foot model.
  Hardware has no simulator truth path.
- **An output arrives a tick late:** check native vs. EnvPool module ordering above.
