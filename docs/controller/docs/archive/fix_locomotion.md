> **ARCHIVED — 2026-08-25.** Historical: the 2026-01 locomotion-entry collapse. The present baseline instability is a different fault — a 2 ms physics integration step — documented in docs/archive/gamma-line-record.md.
> Kept for provenance. Not current guidance; see `docs/RL_ONLY_BASELINE_PLAN.md` and `docs/OPEN_ITEMS.md`.

# Fixing Locomotion Entry Collapse

This doc captures the repeatable workflow (run → log → plot → isolate the interface) and the current best signal for the locomotion-entry failure.

## Symptom

The robot transitions into `LocomotionState` and then collapses shortly after.

The exact transition time varies by config/run (the original report was “~10s”; recent logs showed locomotion starting earlier).

## Control-stack wiring (what must be true)

- `MdlStateEstimator` publishes `stateEstimate()`
- `MdlDesiredState` publishes `desiredCommand()`
- `MdlConvexMPC` reads those and publishes `mpcOutput()` containing:
  - `contact_state[4]` (stance/swing schedule)
  - `Fr_des[4][3]` (desired GRFs in world)
- `LocomotionState` forwards `mpcOutput()` → `wbcCommand()` and publishes `contactPhase()`
- `MdlWBIC` consumes `wbcCommand()` and generates the leg commands

If the robot collapses at locomotion entry, the fastest way to localize is to check: (1) contact schedule, (2) vertical support force, (3) whether WBIC is even being run/used.

## Reproduction (headless)

The build is configured with `CMAKE_INSTALL_PREFIX=/home/tarik/quadruped_ws/quadcontrol`, so the `install` target refreshes `quadcontrol/bin/*`.

```bash
cd /home/tarik/quadruped_ws/quadcontrol
cmake --build build --target install -j

cd bin
./sim.sh -c "simulation.headless=true" -c "supervisor.exit_time=12"
```

Expected console markers:

- Locomotion entry:
  - `[LOCOMOTION] ========== ENTERING LOCOMOTION STATE ==========`
- If the failure signature is present:
  - `[LOCOMOTION][WARN] Low MPC support after entry: ... Fz_sum=...`

## Logging

Supervisor local logging writes MATLAB logs to:

- `quadcontrol/data/current/logs.mat`

Key fields used for this issue:

- `MdlConvexMPC_mpc_contact` (contact schedule)
- `MdlConvexMPC_mpc_Fr_des` (MPC desired GRFs)
- `MdlWBIC_wbc_Fr_des` (WBIC desired GRFs)
- `MdlWBIC_wbc_Fr` (WBIC realized/estimated GRFs)
- `MdlWBIC_wbc_body_pos` and `MdlWBIC_wbc_body_pos_cmd`

## Force plots (HTML)

There is a dedicated plotting scenario in `plot_logs.toml`:

```bash
cd /home/tarik/quadruped_ws/quadcontrol
./plot_logs.py \
  --config plot_logs.toml \
  --scenario forces_debug \
  --out data/current/forces_debug.html \
  --no-show
```

Open `data/current/forces_debug.html` and compare:

- `MdlConvexMPC_mpc_Fr_des` vs `MdlWBIC_wbc_Fr_des`
- `MdlWBIC_wbc_Fr_des` vs `MdlWBIC_wbc_Fr`

## Current failure signature (confirmed)

Right after entering locomotion:

- `contact_state` indicates stance on at least one leg (e.g. `[0 1 1 0]`)
- but the summed vertical support from MPC is near zero:
  - $\sum_{leg} F_{z,des} \approx 0$

This is now detected at runtime by a one-time warning in `LocomotionState::run()` (within the first ~0.5s of locomotion):

- `src/supervisor/SupervisorStates.cc`
  - prints `[LOCOMOTION][WARN] Low MPC support after entry ...`

Example from a recent run:

```
[LOCOMOTION][WARN] Low MPC support after entry: dt=0.001 contact_sum=2.00 Fz_sum=0.0N (weight=139.3N) contact=[0.00 1.00 1.00 0.00]
```

Interpretation: locomotion has begun and the gait schedule expects support, but MPC is not outputting upward force yet. That alone is sufficient to explain an immediate collapse.

## What was fixed earlier (important)

`MdlConvexMPC` was calling MPC `initialize()` every tick, which resets first-run state and breaks tracking.

- `src/modules/MdlConvexMPC.cc`
  - `initialize()` moved to `activate()` (one-time), removed from `update()`

## Remaining hypotheses (ranked)

1. **Locomotion entry produces a few MPC cycles with $F_{z,des}=0$**
   - Possibly due to gait/phase initialization, timing, or desired-state gating.
2. **Locomotion command path changes the body target height and/or WBC weights abruptly**
   - `LocomotionState::onEnter()` sets `floating_base_weight = 0.1f`.
3. **WBIC is being disabled/cleared at entry**
   - `LocomotionState::run()` clears `wbcCommand()` if `use_wbc <= 0.9`.
4. **Mode/command mismatch causes torques to be zeroed**
   - If leg controller sees a mode mismatch, it can zero commands.

## Next triage steps

1. Use `data/current/logs.mat` + `forces_debug.html` to pinpoint whether:
   - MPC is actually outputting zero GRFs for several samples (confirmed in console already), and how long.
2. If MPC stays at/near zero for too long at entry:
   - focus on gait/phase initialization and any “first N iterations” behavior.
3. After the root cause is fixed:
   - restore `LocomotionState::locomotionSafe()` (it is currently forced `true` for debugging).
