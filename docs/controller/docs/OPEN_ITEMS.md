# Open items

**Updated:** 2026-09-14

The current method and protocol are defined in `docs/controller/docs/ICRA_PAPER_REFERENCE.md`.
This page tracks work still required to turn that definition into the final
ICRA evidence set.

## Final experiment set

- Align `common_fall_v1` with the intended `[0.20, 0.75]` m height-band rule.
  Current truth-enabled and vectorized paths use base contact plus roll/pitch
  thresholds instead. Update all three execution paths, add parity tests, and
  rerun affected cells rather than relabeling them.
- Archive one exact completed proposed-controller checkpoint for each of
  training seeds 0, 1, and 2 with its matching VecNormalize state. Checkpoint
  selection is not an evaluation variable and must never differ by direction.
- Use the frozen common disturbance-velocity ladder: 0.5--5.0 m/s in 0.5 m/s
  increments for all controllers and all six directions. `run_ours_ladder.py`
  remains a range-finding tool rather than the final protocol.
- Use evaluation seed identifiers 100--115 inclusive. Decide how those 16
  identifiers are apportioned within each n=100 cell, then use the same mapping
  for every controller and retain it in the raw data.
- Run n=100 episodes for every controller x direction x magnitude x policy-seed
  combination. Aggregate learned methods across three training seeds and report
  training-seed and episode-level variability separately.
- Replace provisional v9 values with the selected current-recipe results.

## Nominal-locomotion evidence

The main claim includes "without sacrificing nominal locomotion performance,"
so the final dataset must cover more than survival. The nominal test is
undisturbed locomotion anchored at 0.7 m/s forward, with forward motion primary
and small lateral/yaw commands included. Freeze the exact lateral/yaw values,
duration, episode count, seed schedule, and no-sacrifice criterion before
collection. Report:

- command-tracking error;
- RMS, peak, percentile, and rate-of-change torque measures;
- mechanical energy and power; and
- mechanical cost of transport.

The analysis now has controller-specific command sources for Kim, the proposed
controller, and Rudin. Before final collection, run a full-log smoke for all
three and assert that tracking, torque, power, energy, and CoT fields are finite
and use the documented references. Older archives with missing channels remain
NaN and must not be filled after collection.

`--survival-only` deliberately omits full traces and journal metrics. Use it for
the large survival ladder, then collect a separate, predeclared nominal and
representative-recovery set through the full logging path.

## Analysis and reporting

- Repair or replace the unstable `j50.py` fit before using it for paper
  thresholds. Its fixed initial guess can converge to a near-zero slope and an
  invalid threshold. The selected estimator, censoring rule, bootstrap unit,
  and monotonicity handling must be frozen with the final protocol.
- Report survival curves first, per-direction 50% thresholds second, and the
  common-grid aggregate score third.
- Account for training interactions consistently. The current proposed recipe
  uses 85 M per seed. Rudin uses 196.608 M per seed when its 1500-iteration
  source stage and official 500-iteration warm start are both counted.
- Compare training wall-clock and CPU resources as well as interactions. The
  pipeline uses no GPU. Record CPU model, allocated cores/threads, parallel env
  count, and the start/end boundaries used for elapsed time; decide whether a
  matched-hardware rerun is required.
- Record nominal locomotion metrics before making a training-efficiency or
  no-sacrifice claim; neither follows from survival alone.
- Regenerate paper tables only from archived, hash-linked raw cells. Do not cite
  `evaluations/analysis/j50_table.csv`, which is overwritten by later analyses.

## Method figure and documentation

- Architecture-figure work is deferred. When resumed, reuse
  `msc-thesis/figures/hierarchical_control_scheme.pdf`, update the thesis-era
  46-observation/24-action labels to 54/25, and decide whether Kim and Rudin
  should be columns or compact insets.
- Once final results land, update `docs/controller/docs/ICRA_PAPER_REFERENCE.md`,
  `evaluation/README.md`, and the selected-artifact paths together.
- Keep `evaluations/analysis/icra_record/` in place as a clearly marked
  superseded force-pulse study. Do not migrate its N.s results into the current
  m/s tables.

## Engineering debt not blocking the method definition

- `docs/controller/docs/modularity_interface_plan.md` remains unimplemented.
- Rendering requires `-DMUJOCO_ENABLE_OSMESA=ON`; X11/GLFW fails in the
  container, and fragmented MP4 output must be remuxed with
  `ffmpeg -c copy -movflags +faststart`.
- The historical Gamma3 30M-versus-40M downward-axis regression remains
  unexplained. It is development history and does not need investigation unless
  a current result makes it scientifically relevant again.
