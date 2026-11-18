> **Historical** — describes the pre-monorepo workflow; see the root
> `README.md` for the current setup.

# quadcontrol — Agent Instructions

## Rules
- Work only inside `quadcontrol/`. Never modify `rtrobot/`.
- Do not change control algorithms (MPC, WBIC, kinematics) unless explicitly asked.
- Keep structure and style consistent with the existing codebase.
- No LCM. All logging must go through rtrobot LogServer/LogClient APIs.
- Use TOML for all configuration. Parameter files live under `config/`.
- Test every change: build and run the simulation before reporting done.

## Build (Linux)

From `quadcontrol/`:
```bash
cmake --build build --target install --config Release --parallel $(nproc)
```

Build is Release by default (required; Debug is too slow for real-time sim).
`RTROBOT_DIR` environment variable must point to the `rtrobot/` checkout.

First-time cmake configure (run once from `quadcontrol/`):
```bash
mkdir -p build && cd build
RTROBOT_DIR=<path to your rtrobot checkout> cmake ..
```
`RTROBOT_DIR` is a sibling checkout under the workspace root
(`quadruped_ws/rtrobot` in this layout) -- point it at wherever `rtrobot/`
actually is on the current machine; don't assume a specific absolute path.

## Run Simulation

```bash
cd bin
./sim.sh
```

`sim.sh` sets `CONFIG_DIR`, `VERSION_DIR`, and `ROBOT_DIR` then launches `./simulation`.

## Architecture

Full details in `docs/ARCHITECTURE.md`. Summary:

- **rtrobot** (`rtrobot/`) provides `ModuleManager`, `Hardware` abstractions, and logging. quadcontrol uses these APIs; do not modify rtrobot.
- **Modules** (`src/modules/`) are the unit of control logic. Each module has a single responsibility and communicates via the **Blackboard** (`include/core/Blackboard.hh`).
- **Supervisor** (`src/supervisor/`) runs the behavioral state machine and activates/deactivates modules by grabbing/releasing them.
- **Controller libraries** (`include/controllers/`, `src/controllers/`) contain the ported MIT Cheetah algorithms (Convex MPC, WBIC). Do not modify these unless explicitly asked.
- **Third-party** (`third-party/`): JCQP, OSQP, Goldfarb, qpOASES. Treat as read-only.

### Module activation at startup

`src/core/CoreModules.cc` creates and activates the always-on modules:
- `LogServer` — rtrobot logging server
- `MdlControlParams` — loads TOML control parameters
- `MdlLegController` — bridges MotorHW ↔ LegController commands
- `MdlStateEstimator` — state estimation (Cheetah container)
- `MdlDesiredState` — desired velocity / gamepad commands

The Supervisor activates behavior modules on demand:

| State         | Modules grabbed                             |
|---------------|---------------------------------------------|
| Passive       | (none)                                      |
| StandUp       | MdlStandUp                                  |
| BalanceStand  | MdlWBIC                                     |
| Locomotion    | MdlConvexMPC, MdlCtGaitScheduler, MdlFootstepPlanner, MdlWBIC |
| RlLocomotion  | MdlRLCommandSource, MdlCtGaitScheduler, MdlFootstepPlanner, MdlRLLocomotionState, MdlWBIC |

### Control pipeline (Locomotion)

```
MdlDesiredState  →  MdlConvexMPC  →  Blackboard (WBC cmd)
MdlCtGaitScheduler  →  MdlFootstepPlanner  →  Blackboard
MdlWBIC  (reads Blackboard)  →  LegCommand  →  MdlLegController  →  MotorHW
MdlStateEstimator  ←  IMU / joint sensors
```

### RL pipeline (envpool / training)

`src/core/RLPipelineRuntime.cc` wraps the module stack for use as an envpool environment. It owns a `ModuleManager` and the RL-specific modules (`MdlRLCommandSource`, `MdlRLLocomotionState`). Use `RLPipelineRuntime` when embedding quadcontrol in a Python RL training loop; see the root `AGENTS.md` and `envpool/agents.md` for envpool build/run instructions.

### Trained RL lines and evaluation

The residual-RL-over-WBIC policies and their training configs live in
`config/robots/sim/envpool_train_*.toml`. The authoritative ICRA description is
`docs/ICRA_PAPER_REFERENCE.md`. The paper's three methods are `kim`, `rudin`,
and `ours`; Epsilon is the internal name of the current three-seed ours recipe,
not a fourth method. `v9_explore` provides provisional proposed-controller
numbers until those results replace it. The official Rudin artifacts are the
three height-adjusted policies under
`../envpool/data/rudin_add_height/v1_seed{1,2,3}`.

`docs/OURS_ARM_TRAINING.md`, `docs/RL_ONLY_BASELINE_PLAN.md`, and
`docs/RL_ONLY_BASELINE_STATUS.md` preserve development history. They do not
override the current paper reference. The old
`evaluations/analysis/icra_record/` records a superseded force-pulse/Gamma5
study and must not supply numbers for the current velocity-change study.

The push-recovery harness uses one entrypoint and no per-cell TOML files; start
with `evaluations/README.md`. Final paper runs use one common fixed velocity
ladder, n=100 per cell, multiple evaluation seeds, and three independent
training seeds per learned method.

## Key files

| Path | Purpose |
|------|---------|
| `src/supervisor/main.cc` | Entry point; loads TOML, activates core modules, starts Supervisor |
| `src/supervisor/Supervisor.cc/.hh` | State machine, module grab/release, local logging |
| `src/supervisor/SupervisorStates.cc` | Per-state enter/exit/update logic |
| `src/core/CoreModules.cc` | Creates and activates always-on modules |
| `src/core/RLPipelineRuntime.cc` | Headless RL runtime (envpool) |
| `include/core/Blackboard.hh` | Double-buffered inter-module data bus |
| `config/default/` | Default TOML configs (`list.toml`, `supervisor.toml`, `control_params.toml`, …) |
| `config/robots/sim/` | Simulation-specific overrides (`simulation.toml`) |
| `docs/ARCHITECTURE.md` | Detailed architecture notes |
| `docs/ICRA_PAPER_REFERENCE.md` | Authoritative paper-facing method and experiment definition |
| `docs/OURS_ARM_TRAINING.md` | Proposed-controller development and artifact history |
| `docs/RL_ONLY_BASELINE_STATUS.md` | Rudin implementation history |
| `docs/OPEN_ITEMS.md` | What is still open |
| `docs/archive/gamma-line-record.md` | Historical: how the RL+WBIC line was arrived at |
| `evaluations/README.md` | Push-recovery evaluation harness and metrics |
| `docs/TODO.md` | Known issues |

## Adding a new module

1. Create `src/modules/MdlFoo.cc` and `include/modules/MdlFoo.hh` following the existing module pattern (inherit `rtcore::Module`, implement `init/uninit/activate/deactivate/update`).
2. Register in `src/core/CoreModules.cc` (always-on) **or** add grab/release logic in `Supervisor.cc` (behavior module).
3. Add any new TOML parameters under `config/default/`.
4. Build and run: `cmake --build build --target install && cd bin && ./sim.sh`.

## Logging

- Register log variables via `LogServer::registerVar()` in your module's `activate()`.
- Deregister in `deactivate()`.
- The Supervisor's local logging is configured in `config/default/supervisor.toml` (`supervisor.log.*`). It is off by default; set `enable = true` to stream to a file.
- For the RL pipeline, `RLPipelineRuntime` streams CSV logs to `/app/envpool/data/current/logs.csv` (env 0 only).

## Configuration

- `config/default/list.toml` — lists all TOML files that ModuleManager loads.
- `config/default/supervisor.toml` — Supervisor timing, auto-transition delays, logging.
- `config/default/control_params.toml` — control gains and limits.
- `config/robots/sim/simulation.toml` — MuJoCo model path, URDF path, initial pose, step period.

## Known issues (see `docs/TODO.md`)

- `StateEstimators.cc` uses `EIGEN_DONT_VECTORIZE` as a workaround; a proper aligned-temp fix is pending.
- `tau_cmd` shows large errors vs `tau_ff`; leg controller torque discrepancy under investigation.
- `SimHWContext` and nested context structs are scheduled for removal.
