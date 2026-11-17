> **ARCHIVED — 2026-08-25.** Superseded: an Alpha-vs-WBIC evaluation design predating the controller-parity work. Alpha's sweep data lives on another machine and is unreproducible here; the Beta line replaced it.
> Kept for provenance. Not current guidance; see `docs/RL_ONLY_BASELINE_PLAN.md` and `docs/OPEN_ITEMS.md`.

# Alpha vs WBIC Journal Evaluation Plan

Date: 2026-08-05

## Objective

Compare the current Alpha policy with WBIC in terms of:

- mechanical cost of transport (CoT),
- body-position and body-orientation tracking,
- resilience and recovery under external impulses, and
- joint torque, mechanical power, and recovery-energy demand.

The evaluation must reuse the comprehensive sweep completed on 2026-08-05. It
must not repeat the complete 2--68 N.s grid merely to obtain more repetitions.

## Existing comprehensive sweep

Run directory:

`evaluations/results/20260805_alpha_vs_wbic_fast`

The completed common grid through 68 N.s contains six episodes per controller,
direction, and impulse condition. The incomplete 72 N.s cells are excluded.

This sweep is retained as the broad disturbance map. It is suitable for:

- the survival heatmap through 68 N.s,
- identifying directional differences,
- locating the approximate survival-to-failure transition for each controller,
- selecting conditions for the focused experiment, and
- reporting exploratory survival results, clearly identified as `n = 6`.

It is not discarded and the full grid will not be rerun.

### Limitations of the existing sweep

- Six episodes provide survival resolution of only 1/6 (16.7 percentage
  points) and wide confidence intervals.
- Its summaries predate the journal telemetry implementation, so they do not
  contain the new pose-tracking, settling-time, torque, power, CoT, and recovery
  energy fields.
- Alpha's strict left/right mirror counterfactual check failed. Independent
  left and right results remain valid, but left/right trials must not be
  presented as exact paired counterfactuals or used for a paired mirror claim.
- The partial 72 N.s data must not be mixed into complete-grid statistics.

## Follow-up experiment

All journal metrics are collected during the same simulation episode. Separate
experiments are not needed for tracking, torque, power, and recovery metrics.

### Phase 1: instrumentation smoke test

Before starting the final run:

1. Run both controllers without a push.
2. Run both controllers at one representative disturbed condition in each of
   the six directions.
3. Use three episodes per controller and condition.
4. Confirm that every summary contains finite pose-tracking, torque, power, and
   energy metrics. CoT may be unavailable when horizontal displacement is below
   the configured minimum, and settling time may be unavailable when an episode
   never settles.
5. Confirm that failed episodes also retain their pre-failure metrics.

This phase contains 42 episodes and should take approximately 8--12 minutes.
It is a validation run, not part of the final statistical dataset.

### Phase 2: no-force baseline

Run 25 episodes for Alpha and 25 for WBIC with no external force: 50 episodes
in total.

Use this baseline for:

- steady-state position and orientation tracking,
- mechanical CoT,
- torque RMS, 95th percentile, and peak,
- torque saturation fraction,
- torque-rate RMS,
- absolute and positive mechanical power, and
- the no-force power reference used to calculate extra recovery energy.

### Phase 3: focused disturbance evaluation

Use the existing six-episode sweep to select a small direction-specific set of
impulses rather than another uniform grid.

For each of the six directions:

1. Locate the survival transition for Alpha and WBIC in the existing sweep.
2. Retain the impulse immediately below the transition, one or more points
   inside the transition, and the impulse immediately above it.
3. Take the union of the Alpha and WBIC selections so both controllers are
   evaluated at exactly the same impulses.
4. Normally use three to five impulses per direction. Add a point only when it
   is required to bracket a controller's 50% survival threshold.
5. If no 50% transition is observed through 68 N.s, report the threshold as
   right-censored (for example, `J50 > 68 N.s`) or extend only that direction.
   Do not restart the full six-direction sweep.
6. Run 25 episodes for every controller and selected cell using the same seed
   schedule for Alpha and WBIC.

Expected size with four selected impulses per direction:

- 4 impulses x 6 directions x 2 controllers x 25 episodes = 1,200 disturbed
  episodes,
- plus 50 no-force episodes,
- approximately 1,250 final episodes total, and
- approximately 4--5 hours based on the observed evaluator throughput.

The exact episode count and runtime must be reported after the transition cells
have been selected and before the final run starts.

## Fixed evaluation conditions

- Compare the saved current Alpha model against WBIC.
- Keep the robot, terrain, gait command, actuator limits, controller settings,
  episode duration, and success/failure definitions unchanged.
- Vary only the runtime external-force specification.
- A push is a single 0.2 s impulse; impulse is reported in N.s and peak force is
  `F = J / 0.2`.
- Run WBIC and Alpha serially because both use LogServer UDP port 5500.
- Do not create per-cell TOML files. Use the evaluation harness's runtime force
  injection.
- Save the model hash, VecNormalize hash, repository revisions/diffs, complete
  configuration snapshot, seed list, and metric definitions with the run.

## Metrics and statistical analysis

### Survival and disturbance resilience

Report, for each controller, direction, and impulse:

- number of successful episodes and total episodes,
- survival proportion with Wilson 95% confidence interval,
- direction-specific survival curve,
- J50 with confidence interval when it is bracketed, and
- censored J50 when the tested range does not cross 50% survival.

Do not pool directions before showing direction-specific results.

### Position and orientation tracking

Report XYZ and roll/pitch/yaw RMSE and integrated absolute error. Also report:

- peak post-push position error,
- peak post-push orientation error,
- final tracking error, and
- settling time under the predefined position and orientation tolerances.

Failed episodes remain in the analysis to avoid survivor bias. Metrics may also
be stratified by survival status as a secondary analysis.

### Joint torque and energy

Report:

- overall and joint-group torque RMS,
- torque 95th percentile and peak,
- fraction of samples near the 65 N.m limit,
- torque-rate RMS,
- absolute and positive mechanical power,
- mechanical CoT during no-force locomotion, and
- post-disturbance extra energy relative to each controller's own no-force
  power baseline.

Continuous metrics use seeded bootstrap 95% confidence intervals. The analysis
seed and number of bootstrap draws must be stored in the protocol output.

## Outputs

The non-plotting analysis command produces:

- `journal_episode_metrics.csv`: one row per episode,
- `journal_metrics_long.csv`: grouped estimates and confidence intervals, and
- `journal_protocol.json`: exclusions, constants, metric definitions, and
  analysis settings.

Command form:

```bash
cd /home/tarik/quadruped_ws/quadcontrol/evaluations
python3 run.py analyse --run <run-name> --expected-runs 25 --draws 2000 --seed 0
```

Plotting is intentionally deferred. The retained broad heatmap and focused
journal dataset should remain separate, with their different sample counts
shown explicitly in captions and tables.

## Stop and review points

1. Stop after the smoke test if any required telemetry is absent or non-finite.
2. Present the direction-specific selected impulses, exact episode count, and
   estimated runtime before launching the final evaluation.
3. Back up the final run after the no-force baseline and at approximately the
   halfway point of the disturbed evaluation.
4. Do not automatically expand into another full sweep. Any targeted extension
   beyond 68 N.s requires review of the completed focused results first.
