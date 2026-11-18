# controller (formerly quadcontrol) — architecture notes

This document summarizes the current software architecture and the changes
made during the Codex-assisted port. It is meant as a guide for future
development by Codex agents or human contributors.

## Overview

quadcontrol is a C++ control stack for a quadruped robot. It builds on the
`rtrobot` runtime for module management, timing, and logging. The control
stack is composed of independent modules (MPC, WBIC, State Estimator,
Leg Controller, etc.) coordinated by a Supervisor state machine.

The control algorithms are largely derived from MIT Cheetah Software, but
only the relevant components were ported and wrapped to fit quadcontrol's
module design and parameter system.

## Core Layers

- Runtime: `rtrobot` provides ModuleManager, Hardware abstractions, and
  logging. quadcontrol uses these APIs directly.
- Modules (quadcontrol): Each control sub-system is a module with clear
  inputs/outputs and a single responsibility.
- Controller Libraries: Ported MIT algorithms live under `include/controllers`
  and `src/controllers`, with shared math/dynamics in `include/dynamics`,
  `include/math`, and `include/utilities`.
- Third-Party: External libraries live under `third-party` (JCQP, OSQP,
  Goldfarb, qpOASES). These are used as-is.

## Module Structure

The primary modules are:

- MdlControlParams: Loads TOML control parameters into Cheetah-style
  parameter structs.
- MdlStateEstimator: Provides state estimates and exposes the Cheetah
  estimator container.
- MdlDesiredState: Owns DesiredStateCommand inputs for the control pipeline.
- MdlConvexMPC: Runs ConvexMPC to produce locomotion targets.
- MdlWBIC: Runs WBIC (WBC), consumes locomotion targets from the
  Blackboard (BalanceStand or MPC output), and publishes LegCommand.
- MdlStandUp: Generates stand-up leg commands when control_mode is Stand Up.
- MdlLegController: Bridges MotorHW into LegController commands and
  applies joint commands to hardware.

- Supervisor: Top-level behavior coordinator that runs the state machine and
  activates/deactivates behavior modules via grab/release.
- Blackboard: Shared, double-buffered data store for inter-module signals.

## Supervisor and Controller Separation

- Supervisor owns state transitions and safety checks; BalanceStand/Locomotion
  generate WBIC command data into the Blackboard.
- MdlWBIC consumes WBC commands from the Blackboard and publishes LegCommand;
  MdlLegController applies the LegCommand to hardware.

## Controller Organization

The port is intentionally minimal. Files are organized by subsystem:

- `controllers/mpc/convex`: Convex MPC, gait, and solver glue.
- `controllers/wbc`: WBIC and locomotion tasks/contacts.
- `dynamics` and `math`: Supporting model and math code.
- `utilities`: Shared helper utilities.

Only the required Cheetah components are included. The full Cheetah tree
is not copied into the repo.

## Configuration and Parameters

- quadcontrol uses TOML for parameters (rtrobot style).
- Control parameters are loaded by MdlControlParams.
- Parameter files live in `config/default` and are referenced via
  `list.toml` and `supervisor.toml`.

## State Scope

Current Supervisor states:

- Passive
- StandUp
- BalanceStand
- Locomotion
- RL_LOCOMOTION (`ControlMode::kRlLocomotion`) -- runs `RLPipelineRuntime`'s
  8-module pipeline (gait scheduler, footstep planner, RL command source,
  locomotion state, WBIC) so a residual-RL policy commands the same WBIC the
  MPC baseline uses. See `evaluation/README.md` and `docs/controller/docs/archive/gamma-line-record.md`
  for the trained lines (Beta1-3, Gamma1-4) built on this state.

Other Cheetah states are excluded for now.

## Logging and Messaging

- LCM is not used. All logging and runtime interaction should go through
  rtrobot logging APIs and module interfaces (LogServer/LogClient).

## Build and Third-Party Notes

- The whole tree, including the controller, builds with Bazel 9 (bzlmod) from
  the repository root: `MODULE.bazel` pins MuJoCo 3.11 and the third-party
  dependencies, and `bazel/` holds the BUILD files for the source checkouts.
- `src/controller/BUILD.bazel` defines the controller libraries in layers
  (`:headers`, `:utilities`, `:dynamics`, `:input`, `:parameters`,
  `:estimators`, `:controllers`, `:mpc`, `:rl_modules`, `:modules`,
  `:mujoco_sim`, `:mujoco_sim_offscreen`, `:mujoco_sim_hw`, `:robot_hw`, `:supervisor`, `:rl_runtime`,
  `:core`) plus the `:simulation` and `:robot` binaries and the C++ tests.
- MuJoCo is linked from the Bazel build (no system-MuJoCo option). The vendored
  optimization libraries (qpOASES, osqp, JCQP, Goldfarb) are built by their own
  `BUILD.bazel` files under `third-party/`; `rtrobot` is a submodule built from
  `bazel/rtrobot.BUILD`.
- `make controller` builds and installs the two binaries and their wrapper
  scripts into `src/controller/bin/`; `make test` runs `bazel test //...` in
  the `ula-dev` container.

See the repository root `README.md` and `AGENTS.md` for the current build and
run steps; `docs/controller/docs/archive/` has older notes kept for provenance.

## Codex Agent Change Summary

Key changes made to align with project constraints:

- Split control components into modules (WBIC, MPC, StateEstimator,
  DesiredState, LegController) coordinated by Supervisor. No monolithic
  MdlMITController.
- Removed LCM usage and relied on rtrobot logging.
- Adopted TOML parameter loading using quadcontrol/rtrobot logic.
- Limited Supervisor states to Passive/StandUp/BalanceStand/Locomotion.
- Added wrapper headers and adapted include paths so the Cheetah port
  compiles cleanly in the quadcontrol tree.
- Ensured third-party libraries are only included from `third-party`.

## Future Development Guidelines

- Keep each control subsystem in its own module.
- Avoid modifying control algorithms unless explicitly requested.
- Prefer TOML parameters and rtrobot logging.
- Keep the Cheetah port minimal and localized to required components.
- Do not copy the full Cheetah tree; only bring in necessary files.
