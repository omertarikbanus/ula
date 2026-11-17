# Baseline/Proposed Controller Parity — Design

Date: 2026-08-18
Status: approved design, not yet implemented

## Policy generations

| Generation | When | Artifacts | Status |
|---|---|---|---|
| `X` / `Y` | April-May 2026 | `envpool/data/260728_torque45_{X,Y}_*` | superseded |
| `Z` / `Z2` | Aug 2026 exploration | `envpool/data/260804_Z*` | superseded |
| Alpha | July 2026, msc-thesis version | `envpool/data/alpha/` | current published |
| **Beta** | this work | trained under the corrected environment | target |

`evaluations/core/controllers.py` has keys for `B`, `X`, `Y`, `Z`, `Z2` only;
Alpha is run by pointing `--x-model` at `envpool/data/alpha/`. Beta needs its
own key and `GAIT_PERIOD_BETA` constant.

## Problem

The WBIC+MPC baseline (`B`) and the RL-over-WBIC proposed controller (`X`)
share a MuJoCo model and the WBIC implementation, but they are launched
through two different configuration stacks:

- `B`: host binary via `bin/sim.sh` -> `list.toml` -> `control_params.toml`
  + `simulation.toml`
- `X`: EnvPool -> `RLPipelineRuntime` (`src/core/RLPipelineRuntime.cc:312`),
  which loads *only* `envpool.toml`

The two stacks disagree on the actuator limits, the friction model, the
commanded body height, the control rate, and several WBIC gains. The
comparison therefore does not isolate the contribution of the RL layer.

Four defects are addressed here. Torque limits, friction, and body height
were raised directly. The fourth — the baseline resisting far more downward
force than the proposed controller — is diagnosed below.

### Evidence for the fourth defect

From `evaluations/results/full_3way`, `down` direction, 16 episodes per cell.
Both force audits confirm an identical delivered impulse.

Caveat: `full_3way` is the **X generation** (April-May), not Alpha. It is the
only baseline-vs-RL sweep present *on this machine* — `symmetry_v2` is the
same generation. Alpha's sweep, including the
`20260805_alpha_vs_wbic_fast` run that `JOURNAL_EVALUATION_PLAN.md` builds
on, was produced on another machine and is not available here. The numbers
below therefore illustrate the failure mode rather than measure Alpha.

This does not weaken the diagnosis. All four root causes are properties of
the two *configuration stacks*, not of any policy: Alpha and Beta are launched
through the same `envpool.toml` path as X, so they inherit the same 500 Hz
rate, the same missing `control_params.toml`, and the same
`floating_base_weight`. Confirming the cliff against Alpha's own sweep is a
task in the plan — it needs that data pulled over from the other machine —
not a precondition for the fixes.

| Controller | 28 N.s | 36 N.s | z at onset -> end of pulse (36 N.s) |
|---|---|---|---|
| `wbic` | 16/16 | 16/16 | 0.305 -> 0.2745, descent arrested |
| `rl_X` | 16/16 | 0/16 | 0.298 -> 0.205, near-linear, no arrest |

All 16 `rl_X` failures occur 0.18-0.21 s after onset: the trunk is driven
through the 0.20 m healthy floor during the pulse and never resists.

## Root causes

Ranked by expected contribution.

**A. Control and integration rate: 1 kHz vs 500 Hz.**
`src/supervisor/main.cc:117` leaves `setStepPeriod` commented out, so the
native path runs at rtcore's 1000 us default. `RLPipelineRuntime.cc:371-374`
sets the period from the MuJoCo timestep (2 ms). Archived traces confirm
this: 1 ms sample period for `wbic`, 2 ms for `rl_X`. The baseline runs its
WBIC QP at twice the rate, and MuJoCo integrates it at 1 ms substeps rather
than 2 ms.

**B/C. WBIC gains and `floating_base_weight` — one coupled mechanism.**
The WBIC QP (`src/controllers/wbc/WBIC/WBIC.cpp`) reconciles two
incompatible wishes under the unactuated floating-base dynamics:

```
z = [ delta_base (6), delta_F (12) ]
minimize  sum W_floating * delta_base^2  +  sum W_rf * delta_F^2
s.t.      [ A*qddot + cori + grav - Jc' * Fr ]_{rows 0..5} = 0
then      qddot[0:6] += delta_base ;  Fr = Fr_des + delta_F
```

`W_rf = 1` always (`WBC_Ctrl.cpp:26`). `W_floating` decides *which* wish
wins; the body task's `Kd_body` decides *how strong* the trunk-acceleration
wish is. The RL path draws the unfavourable value on both:

- `W_floating`: 50 for `LocomotionState` (`SupervisorStates.cc:266`) vs
  1000 for `RLLocomotionState` (`SupervisorStates.cc:378`).
- `RLPipelineRuntime` never loads `control_params.toml`, so WBIC gains fall
  back to the compiled defaults in `include/control/ControlParams.hh`:

| Parameter | baseline (TOML) | proposed (compiled) |
|---|---|---|
| `Kd_body` | 30 | 10 |
| `Kp_foot` | 550 | 500 |
| `Kd_joint` | [3, 3, 3] | [1, 0.2, 0.2] |
| `jcqp_alpha` | 1.0 | 1.5 |

At the moment of the 180 N push, with the trunk descending at ~0.5 m/s, the
vertical body task requests `Kp*dz + Kd*zdot`:

| | Kp term | Kd term | commanded upward accel |
|---|---|---|---|
| Baseline | 100 x 0.03 | 30 x 0.5 | 18 m/s^2 |
| Proposed | 100 x 0.03 | 10 x 0.5 | 8 m/s^2 |

So the proposed controller is locked (W = 1000) onto a task demanding less
than half the correction, while its force channel is muted. For `X`,
`Fr_des` *is* the policy action, so W = 1000 does not re-weight a trade-off,
it deletes the action head — measured gain 0.02
(`config/robots/sim/envpool.toml:100-104`).

**D. Not a cause.** `aBody_des` is zero on both paths
(`ConvexMPCLocomotion.cpp:472`, `MdlRLLocomotionState.cc`), so it was ruled
out.

## Decisions

| Question | Decision |
|---|---|
| Control rate | 500 Hz for both |
| Body height | fixed at 0.32 m for both |
| Friction | simulator mu = 0.6; controller cone = 0.45 (75% margin) |
| Retraining | full retrain; the new generation is named **Beta** |

## Parameter classification

Not every parameter should be common. The two pipelines legitimately differ
in what they *are*: `quadcontrol`'s MPC pipeline and EnvPool's RL pipeline
(`humanoid.h`) instantiate different module sets. The design therefore splits
parameters into two explicit classes, and only the first is parity-enforced.

### Shared — must be identical, checked by `parity_check.py`

These describe the robot, the plant, and the lower-level controller both
pipelines run. A difference here is a defect.

| Group | Parameters |
|---|---|
| Plant | MuJoCo model file, `<option timestep>`, gravity, geom `friction` |
| Actuation | `max_torque` (per joint), MJCF actuator `forcerange` |
| Contact model | `contact_mu`, `_max_Fz` |
| WBIC task gains | `Kp/Kd_body`, `Kp/Kd_ori`, `Kp/Kd_foot`, `Kp/Kd_joint` |
| Task definition | `body_height` |
| Timing | module step period (derived from the model timestep) |
| Estimator | all `[state_estimator]` noise terms, `cheater_mode` |

### Separable — may differ, by design

These belong to one pipeline, or are deliberately tuned per run. They are
documented but not parity-checked.

| Parameter / block | Owner | Note |
|---|---|---|
| `floating_base_weight` | both | See below — allowed to differ, pinned equal for now |
| `control_mode` | both | 0 (MBC supervisor) vs 5 (RL) — selects the pipeline |
| `[rl_command_source]` | RL only | `force_z_max`, `policy_*`, `residual_xy_scale`, `phase_delta*` |
| `cmpc_*`, `jcqp_*`, `Q_*`, `R_*`, `Swing_*`, `RPC_*` | MBC only | Unused by the RL path, which never builds ConvexMPC |
| `initial_position`, `initial_leg_joint_deg` | both | Spawn pose only; the MBC path stands up first, the RL path does not |
| Supervisor auto-transition times | MBC only | No supervisor FSM in the RL runtime |
| External-force block | both | Written per cell by the evaluation harness |
| Curriculum, episode length, force randomisation | RL training only | |
| Logging, render, video | both | |

### `floating_base_weight`

This one is deliberately in the separable class. It is a legitimate tuning
knob and **may differ between training and inference** — a policy can be
trained at one value and evaluated at another, and it is the parameter most
likely to be swept.

For the Beta evaluation both controllers use **50**. That is a decision for
this round, not an invariant: it is the MBC path's existing value
(`SupervisorStates.cc:266`) and it restores authority to the policy's force
head, which W = 1000 suppresses to a gain of 0.02.

The value is not settled. The existing fbw sweep (1, 10, 100, 1000) ran under
the old `Kd_body` and the old 1 kHz/500 Hz split, so its results do not
transfer. Re-run it after the other fixes. Whenever the two controllers are
compared, whatever value is chosen must be applied to **both** and stated in
the results — an unequal value at evaluation time invalidates the comparison
even though the parameter itself is separable.

## Design

### 1. Torque limits

Unitree Go2: abad 23.7, hip 23.7, knee 45.43 N.m. The current
`[23.7, 45.43, 45.43]` has the hip entry wrong, so this is a correction
everywhere, not only an alignment.

| Location | Now | After |
|---|---|---|
| `config/default/control_params.toml:31` | `[23.7, 45.43, 45.43]` | `[23.7, 23.7, 45.43]` |
| `config/robots/sim/envpool.toml:60` | `[65, 65, 65]` | removed (inherits) |
| `config/robots/sim/envpool_train_*.toml` | `[23.7, 45.43, 45.43]` | removed (inherits) |
| `include/modules/MdlLegController.hh:58` | `(65, 65, 65)` | `(23.7, 23.7, 45.43)` |
| `include/estimators/StateEstimatorTypes.hh:125` | `(17, 17, 26)` | `(23.7, 23.7, 45.43)` |
| `models/go2/scene.xml` actuators | `forcerange="-125 125"` x12 | +/-23.7, +/-23.7, +/-45.43 |

The MJCF change makes the plant enforce the limit, so no code path can
bypass the software clamp.

`evaluations/core/metrics.py:34` replaces the scalar `TORQUE_LIMIT_NM = 65.0`
with a per-joint vector; `torque_saturation_fraction` compares each joint
against its own limit using the existing `range(offset, 12, 3)` grouping.
Today the baseline's saturation is 0 by construction, since 45.43 can never
reach 0.99 x 65. `evaluations/journal_metrics.py:314` exports the vector.

Out of scope, documented as a modelling assumption: Go2's real torque limit
falls off with joint velocity. A flat limit is retained.

### 2. Friction

Simulator: neither `models/go2/robot.xml` nor `scene.xml` sets `friction`,
so MuJoCo's default 1.0 applies today. Set `friction="0.6 0.005 0.0001"`
explicitly on the four `go2/foot_*` geoms and on the `floor` plane, so the
result does not depend on MuJoCo's pairwise combination rule.

Controllers: mu = 0.45, replacing the hardcoded 0.12 in
`SingleContact.cpp:14` and both `setup_problem` calls
(`ConvexMPCLocomotion.cpp:43` and `:630`).

Implemented as a single `contact_mu = 0.45` knob under `[user_parameters]`
in `control_params.toml`, plumbed through `MIT_UserParameters`, so WBIC and
MPC read one number. Depends on item 4b.

Out of scope, flagged: `_max_Fz = 650` N/foot (`SingleContact.cpp:7`) and
MPC's `f_max = 650` are ~4.4x body weight on a 15 kg robot and unreachable
under real torque limits. Consistent across both controllers, so not a
comparison defect.

### 3. Body height

- Baseline: effective height today is **0.30**, not the 0.29 in the header.
  `ConvexMPCLocomotion.h:139` is dead — `ConvexMPCLocomotion.cpp:119`
  overwrites `_body_height` on every `run()` from a robot-type switch, and Go2
  is built as `RobotType::MINI_CHEETAH` (`MdlLegController.cc:39`), which
  selects 0.3. This matches the measured `prepush_z` of 0.302. Replace that
  switch and the `< 0.02` fallback at `:231` with the configured value, and
  update the `_body_height` / `_body_height_running` header defaults.
- Proposed: replace the `reset_z - 0.5 * avg_foot_des_z` plus clamp logic in
  `MdlRLLocomotionState.cc:126-201` with the same constant.

Implemented as one `body_height = 0.32` knob under `[user_parameters]`, read
by both. This removes the RL height's coupling to
`simulation.initial_position`, which was the fragile part.

This drops the RL path's swing-foot-averaging compensation. That is the
intent of "fix both to a value": the two controllers then command literally
the same trunk height. The retrain absorbs the change.

Spawn poses (`initial_position` z 0.05 vs 0.30; `initial_leg_joint_deg`
`[10,-80,150]` vs `[10,-50,90]`) are left as they are. They now affect only
the pre-locomotion transient, and both settle well before the 6.864 s onset
window.

### 4. Controller parity

**4a. Both at 500 Hz.** Rather than hardcoding `setStepPeriod(2000)`, the
native path derives the period from the model exactly as the RL path does:
`mm.setStepPeriod(simHWGetStepPeriod(driver))` in `src/supervisor/main.cc`.
Add an explicit `<option timestep="0.002"/>` to `models/go2/scene.xml`. The
MuJoCo model becomes the single source of truth for both paths, so the rates
cannot silently diverge again. Verified by the baseline trace sample period
moving from 1 ms to 2 ms.

**4b. RL path loads `control_params.toml`.** `RLPipelineRuntime.cc:312`
appends the shared `control_params.toml` first, then the sim config, so
per-experiment overrides still win. This fixes `Kd_body`, `Kp_foot`,
`Kd_joint` and `jcqp_alpha`, and is what makes the shared `contact_mu`,
`body_height` and `max_torque` knobs work at all.

**4c. `floating_base_weight`.** One configurable knob read by both
`LocomotionState::onEnter` and `MdlRLLocomotionState`, replacing the two
hardcoded values (50 and 1000). Set to 50 for both for this round. It stays
in the separable class — see the classification section above for why, and
for the condition attached to using it in a comparison.

**4d. Config duplication.** `envpool_train_{X,Y,Z,Z2}.toml` are full parallel
copies of `envpool.toml`; that duplication is how the 65 vs 23.7 train/eval
drift arose. Refactor them to `%include envpool.toml` plus their
training-specific deltas only, as `envpool_fbw10.toml` already does.

## Re-validation

1. Rebuild `quadcontrol` and EnvPool; `ctest` green.
2. **Parity check** (`evaluations/parity_check.py`, new). Both runtimes log
   their effective values for every parameter in the **shared** class once at
   startup. The script runs one no-force episode per controller and fails if
   any of them differ. Separable parameters are logged and reported
   side by side, but never fail the check. Land this *before* the retrain so
   it gates everything after, and keep it as the regression guard against
   this class of defect.
3. Re-run the `floating_base_weight` sweep; pick one value for both.
4. Train **Beta** under the corrected environment.
5. Re-run the full sweep for both controllers -> `journal_metrics` -> J50.
6. Report whether the `down` cliff (16/16 -> 0/16 between 28 and 36 N.s)
   survives the fixes.

## Consequences

- All existing sweep results, including `full_3way` and the 2026-08-05
  comprehensive sweep, are superseded. They were produced under mismatched
  conditions and must not be mixed with post-fix data.
- Every saved policy — `X`, `Y`, `Z`, `Z2` and Alpha — is invalid under the
  corrected environment. Alpha remains the citable result for the current
  msc-thesis draft; Beta supersedes it only once its sweep completes.
- `evaluations/core/controllers.py` needs a `Beta` key and a measured
  `GAIT_PERIOD_BETA`; the existing `GAIT_PERIOD_*` values do not transfer,
  since the 500 Hz change alters the gait timing.
