# ICRA paper reference: hierarchical residual learning for quadruped control

**Updated:** 2026-09-14

This is the authoritative paper-facing description of the current method,
controller comparison, training recipe, and evaluation protocol. Collaborators
and research agents should start here. When an older plan, status note, thesis
chapter, code comment, or force-pulse result disagrees with this page, this page
defines the current study.

The supporting documents preserve development history and implementation
detail. They are not alternative definitions of the paper experiment.

## Research question and contribution

**Research question.** Can a learning-based controller exploit the adaptability
and performance benefits of reinforcement learning while preserving the
reliability, structure, and practical applicability of an underlying
model-based controller?

The primary contribution is a **hierarchical residual-learning controller built
on a model-based locomotion stack**. The policy does not simply add torque or
ground-reaction-force residuals. Its 25-dimensional action modifies several
levels of the hierarchy:

- commanded body velocity and yaw rate;
- desired stance-leg ground reaction forces;
- per-leg footstep locations in the horizontal plane;
- desired body height; and
- gait phase progression, allowing cadence adaptation.

The gait scheduler, footstep planner, whole-body controller, and joint-level
control remain explicit parts of the execution path. Disturbance recovery is a
demonstration of what this structured learning interface can acquire, rather
than the sole contribution of the work.

The expected principal empirical claim is that the proposed controller improves
disturbance recovery, particularly lateral recovery, without sacrificing
nominal locomotion performance. A secondary training-efficiency claim may be
made only after the final three-seed data support it.

## Controller comparison

The paper has exactly three methods. Internal names such as Gamma, Delta, v1,
v9, v10, and Epsilon identify development or training runs; they are not
additional methods.

| harness key | paper label | control pipeline | policy rate |
|---|---|---|---|
| `kim` | Kim et al. | convex MPC -> footstep planning -> WBIC -> joint commands | model-based reference |
| `rudin` | Rudin et al. | end-to-end PPO -> 12 joint-position targets -> fixed joint PD | 50 Hz |
| `ours` | Proposed / Ours | PPO -> hierarchical task-space residual interface -> gait scheduler, footstep planner, and WBIC -> joint commands | 100 Hz policy; 500 Hz lower-level stack |

All three use the same Go2 model and actuator force ranges: 23.7, 23.7, and
45.43 N.m for the abduction, hip, and knee joints. The Rudin environment reads
these limits from the shared MJCF; it does not use the source recipe's stale
35.55 N.m calf value.

Kim's convex-MPC footstep planner and the proposed pipeline each limit relative
foot placement to 0.30 m. These are equivalent method-specific implementations,
not a parameter imposed on Kim by the proposed controller.

### Rudin baseline recipe

The official baseline artifacts are
`envpool/data/rudin_add_height/v1_seed{1,2,3}/model_500.pt`. The paper-facing
name remains **Rudin et al.**; the implementation details must transparently
state the following modification without turning it into the controller name.

Each policy first trains for 1500 iterations using the ported
`unitree_rl_gym` Go2 recipe, then warm-starts for 500 iterations from its own
matching seed with `base_height_scale = -30` and
`base_height_target = 0.30` m. The extra 500 iterations are part of the official
baseline recipe. The correction aligns the learned posture with the nominal
stance of the other controllers and produces a practically meaningful Go2
posture. The resulting no-disturbance mean base heights for seeds 1--3 are
0.304, 0.298, and 0.286 m.

The target differs slightly from the model-based stack's 0.32 m command; both
are conventional nominal Go2 heights and the 0.02 m difference is not treated
as scientifically material. Three independently trained seeds are reported as
an aggregate with seed-level variability. Individual seeds remain available
for transparency.

At 4096 environments and 24 steps per PPO iteration, the complete Rudin recipe
uses 196.608 M environment interactions per seed: 147.456 M for the initial
1500 iterations and 49.152 M for the height-adjustment stage. Use this full
total—not only the warm-start stage—when assessing training efficiency.

## Proposed-controller training recipe

The current paper recipe is internally named **Epsilon**. The internal name
belongs in artifact paths and reproducibility notes, not as the method name in
paper prose. The paper should call it the proposed controller or our
controller.

The trained models, evaluation protocol, and final measured result are recorded
in `docs/controller/docs/EPSILON_PROPOSED_MODEL.md` (the git tag `pass1`).

`experiments/archive/run_ramp123.sh` (the git tag `pass1`) trains three independent seeds, 0, 1, and 2, from
scratch. Each seed receives 85 M environment steps with 256 parallel
environments. The horizon was selected because earlier runs continued to learn
through approximately 70 M steps; the additional margin permits convergence to
be assessed. Training is complete before the controlled comparison and is not
treated as an evaluation variable. Record the exact completed checkpoint used
for each seed.

| quantity | value |
|---|---|
| environment | `QuadrupedWBC-v0` |
| observations / actions | 54 / 25 |
| training seeds | 0, 1, 2 |
| total interactions | 85 M per seed |
| PPO learning rate | fixed `1e-5` |
| entropy coefficient | fixed `0.05` |
| policy standard-deviation clamp | `[0.05, 0.30]` |
| disturbance sampler | six signed cardinal directions, additive velocity changes |
| ceiling schedule | 1.0 m/s through 8.1 M steps; 2.0 m/s through 24.3 M; 3.0 m/s through 85 M |

The schedule is implemented inside one uninterrupted training run. Its clock is
control steps per environment; the launcher derives the per-environment total
and the two fractional boundaries from the requested aggregate step count. The
first two stage lengths remain fixed when the overall horizon changes.

The 1.0 m/s matched-envelope run and the `ent_coef = 0.01` run are optional
diagnostics, not required paper ablations. The six-direction, wider-envelope
training distribution is part of the proposed method and need not be made
identical to Rudin's horizontal training distribution.

### Development models and provisional numbers

The three-seed Epsilon evaluation is complete as of 2026-09-15 and is the
result of record: **77.29 +/- 1.15** over seeds 0, 1, 2 at n=100 per cell. See
`docs/controller/docs/EPSILON_PROPOSED_MODEL.md` (the git tag `pass1`) for the artifacts, per-force grids, and
provenance. `v9_explore` no longer supplies provisional numbers for the
proposed arm. It remains the leading evaluated predecessor, and its
five-stage chain is development history, not the paper training recipe. The
archived n=30 fixed-grid score is 59.94%. An n=100 remeasurement scored 62.82%,
but its simulator build did not match the one used to train v9, so it must not
be presented as the final controlled three-arm result.

The v8-to-v9 boundary changed both learning rate (`1e-6` to `1e-5`) and entropy
coefficient (0.01 to 0.05). Do not attribute the improvement to entropy alone.
v10 is a diagnostic continuation of v9. It is not an independent paper method;
the current recipe incorporates the relevant longer-horizon and checkpoint
selection lessons from both runs.

Details, hashes, and negative development experiments remain in
`docs/controller/docs/OURS_ARM_TRAINING.md` (the git tag `pass1`). They should not be prominent in paper-facing
summaries unless needed to justify a final design choice.

### The capture-point clamp, and why it is not a confound

Two different constants with similar names govern two different arms, and they
are not the same knob:

| arm | constant | file | value |
|---|---|---|---|
| proposed | `kPRelMax` | `src/modules/MdlFootstepPlanner.cc:142` | 0.30 |
| Kim | `p_rel_max` | `src/controllers/mpc/convex/ConvexMPCLocomotion.cpp:330` | 0.30 |
| Rudin | none - no footstep planner | - | - |

Kim's value has been 0.30 since before this study and its file is untouched.
The proposed arm's was 0.15 and was raised to 0.30 in commit `dfdd18d`, "Match
the learned arm's capture-point clamp to the MPC's", precisely so the two arms
clamp the identical quantity identically; the reasoning is recorded in the
comment at `MdlFootstepPlanner.cc:133`. The measured effect on the learned arm
is real (v9: 62.82 at 0.15, 59.78 at 0.30, concentrated in `fwd` and `back`),
which is why only `ours` results are keyed to the simulator hash.

**Consequence for the comparison table.** A rebuild that changes `kPRelMax`
invalidates `ours` results only. Kim and Rudin results remain valid across that
rebuild, so the fact that they were collected on `81f6ffcd` rather than
`431313...` is a provenance record, not a caveat, and neither baseline requires
re-measurement. Earlier notes in this repository claimed Kim shared the clamped
planner and needed a re-run; that was wrong and is withdrawn.

## Final evaluation protocol

The implementation has been checked against `MdlSimDriver`, `ForceSpec`, and
the RL evaluator. The current evaluation path has these semantics:

- The disturbance is one instantaneous change to the floating-base linear
  velocity, not a force integrated over time.
- `add` semantics superpose the requested delta-v on the current world-frame
  base velocity. The three components are applied directly to `qvel[0:3]`;
  `xfrc_applied` remains zero.
- Directions are forward, backward, left, right, up, and down. The requested
  body-frame vector is rotated using the base orientation latched when the
  disturbance becomes active.
- For Kim and the proposed controller, onset is a uniformly drawn normalized
  gait phase after three complete gait cycles. Rudin has no gait scheduler, so
  the evaluator uses a 0.4 s phase-like clock solely to place the disturbance;
  this clock is not observed or used by its policy.
- The final `common_fall_v1` criterion declares failure on trunk contact above
  1 N, absolute roll above 0.8 rad, absolute pitch above 1.0 rad, or a
  non-finite simulator state. The native and vectorized RL evaluation paths
  apply this same rule. The `[0.20, 0.75]` m base-height band is retained only
  as a fallback for legacy logs without simulator-truth telemetry; it is not
  the paper evaluation criterion.

Final paper runs use the identical disturbance-velocity ladder for every
controller: **0.5 through 5.0 m/s in 0.5 m/s increments**, in all six
directions. Independently extending each method until it first reaches zero
survival produces unequal grids and is acceptable only for developmental range
finding.

Each controller x direction x magnitude cell uses n=100 episodes. Final results
use evaluation seed identifiers **100 through 115 inclusive** rather than the
historical default seed 42. Their exact allocation within the n=100 cell remains
an open protocol detail. Whatever allocation is selected must be identical for
all controllers and retained in the raw metadata.

For learned controllers, training seed is the unit of method replication.
Report mean and seed-level variability across the three independently trained
policies. Episode-level binomial or bootstrap uncertainty describes evaluation
variation within a trained policy and must be reported separately; pooling 300
episodes does not create 300 independent training runs.

### Outcome hierarchy

Report disturbance recovery in this order:

1. per-direction survival curves, which preserve the complete response;
2. per-direction 50%-survival velocity thresholds, as interpretable summaries;
3. a fixed-grid aggregate survival score, as a compact secondary metric.

The nominal-locomotion comparison is an undisturbed locomotion test anchored at
0.7 m/s forward speed. Forward locomotion is primary, with small lateral and yaw
commands included. It reports energy consumption, joint torque and torque-rate
measures, command tracking error, and mechanical cost of transport. Survival
alone cannot support the claim that robustness improved without sacrificing
nominal performance. The exact lateral/yaw commands, trial duration, and
no-sacrifice criterion remain open. Metric definitions and missing-data
constraints are documented in `evaluation/README.md`.

Training efficiency is assessed with environment interactions, wall-clock
training time, and CPU resources. This training pipeline does not use a GPU.
Reports must record enough CPU and host information to interpret wall-clock
differences rather than presenting time without its compute context.

## Comparability and publication rules

- Archive the exact model/checkpoint, normalization state when applicable,
  training manifest, repository revisions, config text, simulator hash, and raw
  evaluation cells used for every reported result.
- Evaluate all controllers on the same Go2 plant, actuator limits, nominal
  friction, disturbance ladder, initialization distribution, scoring rule, and
  evaluation-seed schedule.
- Keep the `common_fall_v1` contact, attitude, and numerical-validity criterion
  identical in native, serial RL, and vectorized RL paths.
- Keep method-specific training procedures explicit. Fair comparison does not
  require identical training disturbances or policy rates.
- Record one exact completed proposed-controller checkpoint per training seed;
  never select different checkpoints for different disturbance directions.
- Do not mix the current velocity-change results in m/s with the older 0.2 s
  force-pulse results in N.s.
- Do not use `evaluations/analysis/j50_table.csv` as a source: it is transient
  output overwritten by analyses. Paper values must come from archived,
  hash-linked result directories.

The Rudin forward row currently has substantially larger between-seed variation
than the other directions (85.9%, 73.0%, and 45.2% in the existing row-level
summary). This is a useful warning about seed-level reporting, not a final
three-arm conclusion.

## Architecture figure

Reuse and update the existing thesis asset
`msc-thesis/figures/hierarchical_control_scheme.pdf`, whose LaTeX source context
is in `msc-thesis/chapters/chapter3.tex`. It already captures the proposed
hierarchical interface. For the ICRA version, add a compact comparison with the
Kim and Rudin pipelines and update legacy dimensions where necessary; the
current proposed interface is 54 observations and 25 actions, not the older
46/24 labels in the thesis chapter. This update is intentionally deferred until
the surrounding protocol and paper presentation are ready.

## Open questions for the next documentation pass

These are intentionally recorded here so they are not lost. They are not
license to invent defaults during final data collection.

1. How should the 100 episodes in each cell be apportioned across evaluation
   seed identifiers 100--115? In particular, are these 16 base-seed blocks or
   individual episode seeds, and how are the remaining episodes assigned?
2. Which exact completed checkpoint and matching normalization state will be
   designated for each of proposed-controller training seeds 0, 1, and 2?
3. What exact small lateral-velocity and yaw-rate commands accompany the
   primary 0.7 m/s forward nominal-locomotion condition?
4. How long is each nominal trial, how many episodes are collected, and which
   initialization/evaluation-seed schedule is used?
5. What quantitative criterion supports "without sacrificing nominal
   locomotion performance": descriptive parity, a percentage tolerance, or a
   formal non-inferiority margin for each metric?
6. Which CPU model, allocated cores/threads, parallel-environment count, and
   wall-clock boundaries are reported for training-efficiency comparisons?
7. Should wall-clock results be measured anew under matched hardware, or should
   existing run logs be reported with their original hardware context?
8. When the architecture figure work resumes, should the ICRA figure be a
   three-column Kim/Rudin/proposed comparison or a detailed proposed pipeline
   with the baselines shown as compact insets?

## Documentation map

| purpose | source |
|---|---|
| current paper definition | this file |
| evaluation commands, runtime injection, and metrics | `evaluation/README.md` |
| proposed-controller development provenance | `docs/controller/docs/OURS_ARM_TRAINING.md` at tag `pass1` |
| Rudin implementation history | `docs/controller/docs/RL_ONLY_BASELINE_STATUS.md` at tag `pass1` |
| official Rudin artifacts | `envpool/data/rudin_add_height/CONTENTS.md` |
| architecture implementation | `docs/controller/docs/ARCHITECTURE.md` |
| remaining work | `docs/controller/docs/OPEN_ITEMS.md` at tag `pass1` |
| superseded force-pulse study | `evaluations/analysis/icra_record/` |
