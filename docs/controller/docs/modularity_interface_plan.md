# Modularity + Interfaces Plan (Multi-threaded)

This document evaluates current modules and proposes explicit interfaces to
reduce pointer coupling while preserving the ModuleManager-driven structure.

## Design Goals
- No module-to-module pointers (only data handles), except for Supervisor which
  is the orchestrator per `rtrobot/doc/html`.
- Single writer per output signal.
- Read-only data access for consumers.
- Deterministic update order.
- Minimal changes to existing control algorithms.
- Prefer academic naming conventions for new modules and data patterns.
- New code follows modern C++ best practices (RAII, const-correctness, no
  raw owning pointers, minimal macros, explicit ownership).
- **Strong rule:** Architecture must follow `rtrobot/doc/html` guidance.
  In particular, Supervisor is the high-level orchestrator that finds
  modules via `ModuleManager::findModule()` and coordinates behavior via
  `grabModule()`/`releaseModule()`. All design changes must align with this.

## Current Friction Points
- Modules hold raw pointers to each other and mutate shared structs.
- Supervisor states should not access live module objects directly.
- Command application can be triggered from multiple places.
- Execution order is implicit and relies on ModuleManager scheduling.

## Module Inventory and Interfaces

### Logging / Supervisor
- **Supervisor**
  - Inputs: `Time`, config, `ModeState` (optional)
  - Outputs: `ModeCommand`, session control (start/stop), logging control
  - Notes: Owns the high-level state machine and coordinates behavior modules
    via grab/release. Should avoid heavy control math in update().

- **LogServer**
  - Inputs: data streams to log
  - Outputs: log data

### Shared Data Store
- **Blackboard** (singleton, non-module)
  - Inputs: published control data (from modules)
  - Outputs: read-only data handles for consumers
  - Notes: The only shared store for cross-module data buffers.

### Core Control Modules
- **MdlControlParams**
  - Outputs: `ControlParams`, `UserParams`
  - Single writer: MdlControlParams

- **MdlStateEstimator**
  - Inputs: `SensorState` (IMU, joint states, contact phase)
  - Outputs: `StateEstimate`
  - Single writer: MdlStateEstimator

- **MdlDesiredState**
  - Inputs: user input device, config
  - Outputs: `DesiredCommand`
  - Single writer: MdlDesiredState

- **MdlConvexMPC**
  - Inputs: `StateEstimate`, `DesiredCommand`, `UserParams`
  - Outputs: `LocomotionCtrlData` (WBIC targets)
  - Single writer: MdlConvexMPC

- **MdlWBIC**
  - Inputs: `StateEstimate`, `LegControllerData`, `UserParams`,
    `LocomotionCtrlData`
  - Outputs: `LegCommand`, `WbcTelemetry`
  - Single writer: MdlWBIC
  - Notes: WBIC remains a module; it consumes inputs and produces commands.

- **MdlStandUp**
  - Inputs: `LegControllerData`, `ControlParams`
  - Outputs: `LegCommand`
  - Single writer: MdlStandUp (only when active)

- **MdlLegController**
  - Inputs: `LegCommand`
  - Outputs: `LegControllerData` (q/qd/p/v/J)
  - Single writer: one active controller module at a time.

### Hardware Modules
- **MdlSimDriver / MdlMotorMaster**
  - Inputs: actuator commands
  - Outputs: raw joint/IMU state (`SensorState`)
  - Notes: hardware modules only feed sensor state.

## Data Contracts (Value Types)
These are plain structs, copied or double-buffered:
- `SensorState` (raw joint pos/vel/tau, IMU)
- `StateEstimate` (rpy, position, velocities, contact estimate)
- `DesiredCommand` (user intents)
- `ControlParams` / `UserParams`
- `ModeCommand`
- `LocomotionCtrlData` (MPC output and WBIC command)
- `LegCommand` (LegController commands)
- `WbcTelemetry` (optional)
- `HealthStatus` (module health + timestamp)

## Modularity Guidelines (Rules of Engagement)
1) **Single writer per output**
   - Exactly one writer per output signal per cycle.
2) **Typed frame inputs**
   - Modules read value-type frames (no ControlFrame); they do not mutate shared data.
3) **Supervisor is the orchestrator**
   - Supervisor owns behavior pointers and uses grab/release to coordinate.
4) **Thread-safe data handoff**
   - Double-buffered structs with atomic index flipping; no mutexes in update().
5) **Narrow interfaces**
   - Modules depend on data handles, not concrete module types.
6) **No allocations in update()**
   - Pre-allocate; avoid dynamic memory and blocking calls.
7) **Explicit mode transitions**
   - Supervisor publishes ModeCommand; modules do not switch modes directly.
8) **Isolate LegController writes**
   - One controller writes LegCommand; apply once per cycle.
9) **Health flags and fault containment**
   - Modules publish health/timestamp; Coordinator falls back safely.
10) **Logging is read-only**
   - Logging/visualization reads data only; never mutates control state.

## Pointer Elimination Strategy

### Replace Module Pointers with Data Handles
- Each module exposes **one write handle** to its outputs in the Blackboard.
- Other modules hold **read handles only** (no module pointers).
- Handles point to data buffers, not modules.

### Double-Buffer Data Store (Lock-Free Reads)
- Writer updates back buffer, then flips an atomic index.
- Readers always read front buffer; no mutex needed.

### Optional Capability Access
- A module must explicitly request a handle for any data it needs.
- Only declared dependencies are allowed (no implicit access).
- This preserves “access everything if needed” but keeps dependencies explicit.

## Interface Wiring (Example)
```
MdlStateEstimator  -> StateEstimate  -> Supervisor, MdlConvexMPC, MdlWBIC
MdlDesiredState    -> DesiredCommand -> Supervisor, MdlConvexMPC
MdlConvexMPC       -> LocomotionCtrlData -> Supervisor
Supervisor         -> LocomotionCtrlData -> MdlWBIC
MdlWBIC            -> LegCommand     -> MdlLegController
MdlStandUp         -> LegCommand     -> MdlLegController (when active)
```

Supervisor owns the behavior module pointers and toggles modules using
grab/release based on ModeState.

## Implementation Plan (Detailed, rtrobot-compliant)
1) **Define data contracts**
   - Create value types: `StateEstimate`, `DesiredCommand`,
     `LocomotionCtrlData`, `LegCommand`.
   - Keep these free of module pointers and STL allocations.
2) **Introduce Blackboard singleton**
   - A shared store that owns double-buffered data for each contract.
   - Provides `publish()` for writers and `read()` for consumers.
3) **Publish outputs from producers**
   - MdlStateEstimator publishes `StateEstimate`.
   - MdlDesiredState publishes `DesiredCommand`.
   - MdlConvexMPC publishes `LocomotionCtrlData`.
   - Supervisor state machine publishes `LocomotionCtrlData` (BalanceStand).
   - Supervisor publishes `ModeCommand`.
4) **Consumers switch to data handles**
   - MdlWBIC consumes `StateEstimate` + `LocomotionCtrlData` + `UserParams`.
   - Supervisor state machine consumes `StateEstimate`, `DesiredCommand`,
     `ControlParams`.
   - MdlLegController consumes `LegCommand` from the active controller module.
5) **Supervisor as orchestrator**
   - Supervisor owns the state machine and activates modules via grab/release
     based on ModeState.
   - Supervisor does not perform control math, only state transitions.
6) **Supervisor-owned state machine**
   - Keep the FSM logic inside Supervisor using explicit state classes.
   - Remove MdlFSM module and its ControlFSMData pointer hub.
7) **Enforce single-writer**
   - Only one controller module writes `LegCommand` per cycle.
8) **Threading boundary**
   - If MPC/WBIC become heavy, move them to ThreadedLoop and sync via
     double-buffered handles (no blocking in Module::update()).

## rtrobot Doc Compliance Additions
These items are explicitly recommended in `rtrobot/doc/html` and are not yet
fully enforced in the plan above. They must be incorporated:

1) **LogServer priority and order**
   - LogServer should be added and activated before other modules.
   - Use a small execution order so it runs early in the loop.
2) **Supervisor activation pattern**
   - Supervisor should be the only behavior module activated in `main()`.
   - Other behavior modules are added but activated via Supervisor
     `grabModule()`/`releaseModule()`.
3) **Config reload best practice**
   - Modules should read config in `activate()` (not only `init()`), so
     re-activation reloads configuration without restarting the process.
4) **No blocking in update()**
   - All blocking IO or heavy computation must live in `ThreadUtil` /
     `ThreadedLoop` threads, synchronized via `sendSync()/waitSync()`.
5) **Logging remains network-oriented**
   - Avoid on-board file IO in real-time updates; LogServer/LogClient pipeline
     is the preferred logging mechanism.
6) **Hardware lifecycle ordering**
   - `initHardware()` should create low-level modules/threads and register
     hardware instances; `cleanupHardware()` should destroy them in reverse.
7) **LogAccessor safety**
   - When using LogAccessor, ensure buffer sizes match the registered sizes to
     avoid overflow (check size argument in getVar()).

## Why Blackboard (Optional)
Blackboard is a shared, system-level data store that provides:
- **Inter-module communication without pointers** (read/write handles only).
- **Thread-safe handoff** via double-buffered structs with lock-free reads.
- **Decoupling of producers and consumers**, which helps when modules move to
  separate threads or get activated/deactivated by Supervisor.

Alternatives:
- **Embed data store in Supervisor**: simpler at first, but ties all data access
  to the Supervisor and makes non-Supervisor modules depend on its lifetime and
  update order.
- **Supervisor-owned store** (non-module): keeps module list smaller but adds
  orchestration coupling and makes it harder to reuse in tests.

We can start with Blackboard only if we want clear separation and concurrency
headroom. If you prefer minimal changes, the Supervisor-owned store is the
least invasive.

## Decisions (Confirmed)
- No ControlFrame; use typed Blackboard channels only.
- Remove GaitScheduler entirely (no module, no data path).
- Move state machine into Supervisor; remove MdlFSM module.
- Keep ActivateCoreModules; Supervisor activates behavior modules.
- Blackboard is a singleton (non-module).
