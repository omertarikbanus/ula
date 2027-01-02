# Evaluation

Check push delivery with a small simulator run, then compare checkpoints on a fixed grid.
From the host repo root, with `make controller` done:

```bash
python3 evaluation/run.py sweep --controllers kim --disturbance velocity \
  --dirs fwd --impulses 0.5 --runs 2 --seed 100 --run-dir quick-kim
```

Expect `fwd_0p5mps` and `noforce` summaries and delivery audits under
`data/evaluation/results/quick-kim/wbic/`. To check a policy, use the Ours command
below with the same small grid and your own checkpoint.

`evaluation/run.py` is the host entry point. It invokes native `sim.sh` for `kim` and
in-container EnvPool for `ours` / `rudin`. All cells use one `ForceSpec`:
native gets a late `-c` override; RL gets a `sim_config_overlay` over its base TOML.
No per-cell TOML is needed. Pass an exact checkpoint and, for SB3, retain its matching
normalizer beside it. Checkpoint width adaptation is not a substitute for matching the
observation semantics.

## Disturbance convention

- **Velocity** (`--disturbance velocity --push-semantics add`): at onset add the requested
  world-frame XYZ vector to base `qvel[0:3]`. This is a single Δv in m/s with no applied
  force. `set` overwrites those components; it can brake the robot or zero components
  unrelated to the push, so do not use it for the paper ladder.
- **Force** (`--disturbance force`): the default sweep type is a 0.2 s force pulse;
  `--impulses` now means N·s, so the corresponding peak force is impulse / 0.2 s.
  Do not compare force-pulse J50 to velocity c50.
- `--force-frame` accepts `world`, `body_latched_at_onset` (full orientation latched once)
  and `body_continuous` (tracks current orientation throughout a force pulse). The
  `external_force` and `external_force_max` TOML vectors are N with `force`, m/s with
  `velocity`. Set the magnitudes when changing type; the driver rejects velocity values
  above 20 m/s. The target body is `go2/base_link_inertia`.
- First onset is the crossing of `external_force_onset_phase` after three complete gait
  cycles. A negative phase selects U[0,1) per episode. Kim and Ours use the full-cycle
  scheduler phase, not stance/contact flags. Rudin has a 0.4 s placement clock, invisible
  to the policy. Fast learned cadence can put onset into the initial transient; inspect
  actual onsets. No-force controls latch the same way. The first log row is generally
  before the latch; use the recorded onset, not that row's zero.

## Commands and outputs

Run from the host repository root:

```bash
CHECKPOINT=/app/data/checkpoint/quadruped_ppo_model.zip
RUN=full-checkpoint
python3 evaluation/run.py sweep --controllers ours --disturbance velocity \
  --push-semantics add --force-frame body_latched_at_onset \
  --dirs fwd,back,left,right,up,down --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0 \
  --runs 100 --seed 100 --survival-only \
  --rl-model-ours "$CHECKPOINT" --run-dir "$RUN"
python3 evaluation/run.py probe --controllers kim,ours --disturbance velocity \
  --impulses 1,2,4,8 --rl-model-ours "$CHECKPOINT"
python3 evaluation/run.py ablation --controller ours --feature pulse
python3 evaluation/run.py inspect --controller ours --param on_duration --range 0.05,0.4,8
python3 evaluation/run.py analyse --run "$RUN" --expected-runs 100 --draws 2000 --seed 0
python3 evaluation/plot.py --test "$RUN"
python3 evaluation/j50.py --run "$RUN"
python3 evaluation/journal_plots.py --run "$RUN" --direction fwd --controllers wbic rl_ours
```

Set `CHECKPOINT` to your artifact path. For journal tracking and effort, collect traced
cells by omitting `--survival-only`; the Ours sweep above is for survival.

For Rudin use `--rl-model-rudin` with an rsl_rl `.pt` on the mount, with or without
`--survival-only`; its traced cells leave contact duty and action peaks empty, which its log does
not have. For Kim omit the model and `--survival-only`. `probe` is an adaptive range finder, not a
fixed-grid result. The CLI defaults to 25 episodes and seed 42, so set the comparison parameters
explicitly.

All ordinary simulator commands share the nonblocking lock
`src/controller/data/current/.simulator.lock` for UDP 5500 and the shared log. RL-only
`--survival-only` disables logging and bypasses it. Kim-only `--wbic-workers N` with N > 1
uses independent CSV files and ports starting at `--wbic-port-base` (default 5600);
validate serial/parallel parity on a small sweep before using it for an archive. Do not
run separate parallel sweeps on overlapping port ranges. Plotting and analysis need no lock.

| Variable | Default | Contents |
|---|---|---|
| `ULA_EVAL_RESULTS` | `data/evaluation/results` | `<results-run>/<tag>/<cell>/summary.csv`, `cell_meta.json`, traces and audits when enabled |
| `ULA_EVAL_ANALYSIS` | `data/evaluation/analysis` | Figures and tables; many scoped to the results-run name |

Relative environment variable values are resolved against the repo root. RL evaluation
requires its results root within the `/app` mount; native runs and post-processing can
read outside it. Cells are `noforce`, e.g. `fwd_2p5mps` for velocity or `fwd_8Ns` for
force. Use `--skip-existing` only with matching config, seeds, scoring mode and artifact
hashes. Traced cells (including no-force) require at least one trace; `force_audit.json`
checks delivery. The `MdlSimDriver_external_force_applied_world` column is a Δv in m/s
in velocity mode; a logged kick there does not imply force was applied. Force-mode traces
support checks of duration, amplitude, frame and integrated impulse.

## Survival, metrics and figures

`common_fall_v1` uses the 5.5 s post-onset window. Trunk contact >1 N, |roll| >0.8 rad,
|pitch| >1.0 rad, nonfinite state or failure to cover the window means failure. Legacy
traces without truth telemetry fall back to a [0.20, 0.75] m base-height band; do not use
that fallback for paper data. Trace-free vectorized results cannot validate tracking,
effort, push delivery traces, or left/right pre-push equality.

The harness samples a mirror-symmetric start and forward command jitter by default.
Pose jitter mostly decays; phase and command speed are the variations that persist at onset.
Left/right cells share seeds and onset phases. The traced sweep's mirror report checks
exact pre-push equality (fingerprint, row count, onset and scalars) before reporting paired
outcomes, Wilson intervals and exact McNemar. Do not apply a half-cycle offset to those
paired cells. `--no-randomize-init` disables the harness's initialization randomization.

| Measurement | Definition or output |
|---|---|
| Tracking | Command-relative XYZ and wrapped attitude errors: RMSE, integrated absolute, peak and terminal errors. Settling: stays within [0.05, 0.05, 0.03] m and 5° through the remainder of the window. |
| Joint effort | Simulator-side torque RMS, peak and p95 absolute torque; torque rate and time at ≥99% of the clamp (23.7/23.7/45.43 N·m). |
| Power, energy, CoT | Compute mechanical work from torque × joint speed. Absolute CoT = ∫Σ abs(τ·q̇) dt / (mass × gravity × horizontal displacement); Go2 mass 15.017 kg. Report positive/absolute CoT from no-force trials, not electrical energy. |
| Recovery energy | Work in the disturbance window minus matched mean no-force power × duration. |

Tracking references come from `MdlConvexMPC` (Kim), `MdlRLLocomotionState` (Ours), or
`MdlRLJointPD`'s command and nominal posture (PD). Before collecting tracking/effort results,
check a full-log cell for finite required fields. Missing channels in archived logs cannot
be recovered retroactively.

`analyse` writes `journal_episode_metrics.csv`, `journal_metrics_long.csv` and
`journal_protocol.json`. Check exclusions for incomplete and unmatched cells. Survival
uses Wilson intervals; continuous metrics use seeded bootstrap intervals per policy.
`j50.py` bootstraps within ladder rungs and flags thresholds outside the observed range;
`expA_v50.py` handles velocity thresholds and their uncertainty. `paper_stats.py` provides
fixed-range survival AUC, hierarchical bootstrap differences and Holm adjustments. Keep
within-policy intervals separate from variability across independently trained policies.

`plot.py` writes the survival curves, heatmap and overall summary. `j50.py` writes
dose-response plots and tables; its thesis output is not run-scoped.
`journal_plots.py` uses the metric CSVs for tracking and
effort (skips all-missing panels), and archived traces for recovery overlays; select
tiers with `--impulses 0.5:Low 3:Near 5:High`. Publication plots use shared styles and
paired PDF/PNG output; keep the archive rather than citing an overwritten summary table.

## Obstacle-course exam

128 fixed courses at level 8 of 10, 8 robots on each, told to walk straight ahead at 0.8 m/s for up to
45 s, without kicks. Every course has the four obstacles in random order, 1 m apart, built from boxes: 3.2 m
of 16 cm tiles up to 16 cm high, a 20° hill, 3.6 m of blocks up to 20 cm high, and six 15 cm steps up and
down. A robot has crossed once its trunk is past the last one; one more than 2.9 m off the middle has left
the course. Both simulators walk the same courses and share the scoring (`src/rl_env/gpu/course.py`), which
also gives torque, energy and absolute CoT of the robots that crossed. The work is summed over every physics
step; one sample per control tick, as in the metrics above, gives a CoT about 15% lower:

```bash
python3 src/training/gpu/exam.py data/<run>     # MuJoCo Warp, in the GPU image
python3 evaluation/course_exam.py data/<run>    # MuJoCo, in ula-dev; 20 minutes on 8 cores
```

`--courses SEED COUNT` takes other courses, `--speed` another command. Use many courses: on one course the
robots walk nearly the same line and mostly share its fate. The 128 of the exam (seeds from 10,000) and 2,048 more
from 40,000, which the H100 job adds, serve to choose between policies. A claim about the chosen one needs courses that
no choice has seen: seeds from 30,000, 512 of them for +-0.7 points. Compare cost of transport course by course (`costs_of_transport`), as it grows with the course's
difficulty. `--reflex 0|1` turns the bump reflex off or on.

## Common errors

- **Velocity probe aborts:** the default coarse grid includes 32, above the 20 m/s guard.
  Pass a velocity ladder explicitly.
- **Permission denied:** the simulator ran in the container before, as root; see
  [Getting started](getting-started.md#common-errors).
- **The port is in use:** stop the other simulator or use one of the isolated modes above.
- **A plot lacks tracking or effort:** collect traced results with the required channels.
  Trace-free survival and archives with missing channels cannot supply those figures.
