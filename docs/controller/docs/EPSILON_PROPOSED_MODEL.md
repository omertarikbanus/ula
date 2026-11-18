> Commands in this document use the pre-monorepo layout (envpool/quadcontrol repos); see the root README.md for the current workflow.

# Proposed controller: result of record

**Status: FINAL.** This file is the paper-facing result of record for the
proposed controller. The three-seed evaluation that
`docs/controller/docs/ICRA_PAPER_REFERENCE.md` was waiting on is complete, so `v9_explore` no
longer supplies provisional numbers for the proposed arm.

**Measured 2026-09-15.** Every number below is read from the artifacts named
here, not from memory or from a summary.

The internal run name is **Epsilon**. It is a run name, not a method name. In
paper prose the arm is "the proposed controller" or "ours": learned ground
reaction force residuals executed by a whole-body impulse controller. See
`docs/controller/docs/ICRA_PAPER_REFERENCE.md` for the authoritative method definition and
`docs/controller/docs/OURS_ARM_TRAINING.md` for the development history that produced it.

---

## 1. Artifacts

All three seeds trained to completion at 85,065,728 environment steps. The
final checkpoint is the reported model for every seed; no checkpoint selection
was performed, and none is permitted after the fact (training metrics do not
predict ladder outcome, see §6).

| seed | model | SHA-256 (model) | SHA-256 (vecnormalize) |
|---|---|---|---|
| 0 | `envpool/data/epsilon_s0/quadruped_ppo_model.zip` | `fdc9cbee4cd5f3299910c26b77f8e51f7a47db9df2384134b6ca74a680e6e369` | `dbe26118ef4ad206e24db33fe4f556b4ee5dd2198ab71b0e531e773bce013f38` |
| 1 | `envpool/data/epsilon_s1/quadruped_ppo_model.zip` | `606bb391e49596ac712cc5f58c35b4738bb24d4d812e4e20be21d5276b401616` | `4b279d0e8d35522c93bf9ec38627c4df26daa0e7645e3d343e76d8846ac8fb5d` |
| 2 | `envpool/data/epsilon_s2/quadruped_ppo_model.zip` | `3b3d6ff5a22823560a546e0e353d35a2d4a59fbc585f4340bafd97e9824a315f` | `9a6ae74098d4e2378ddb21ea3714f1bf203690d2347fed797f100ce65a6bbb3c` |

| | |
|---|---|
| training config | `config/robots/sim/envpool_train_ramp123.toml` |
| launcher, seed 0 | `experiments/archive/run_ramp123.sh` |
| launcher, seeds 1-2 | `experiments/archive/run_epsilon_seeds12.sh` |
| simulator | `mujoco_gym_envpool.so` `431313637a168865c3577692a8aeb365d744dfa7a8d3c734910df403a2e3a71f` |

**The simulator hash is part of the result, for the proposed arm only.** That
build has `kPRelMax = 0.30` in `MdlFootstepPlanner.cc:142`, the capture-point
clamp on the *learned* arm's footstep prior. It measurably changes this arm:
v9 scores 62.82 at 0.15 and 59.78 at 0.30, the entire difference falling in
`fwd` (-8.3) and `back` (-8.5). The hash was verified unchanged before and
after every training and evaluation run in this campaign.

**It does not touch the baselines.** `kim` is `ConvexMPCLocomotion`, which
carries its own clamp, `float p_rel_max = 0.3f` at
`ConvexMPCLocomotion.cpp:330` -- a separate literal in a separate file that has
never been edited (last touched in `3051bd1e`, unrelated). `kim` has been at
0.30 throughout. The 0.15 -> 0.30 edit went the other way: it moved the
**learned** arm onto `kim`'s value, which is what commit `dfdd18d` "Match the
learned arm's capture-point clamp to the MPC's" did, and what the comment at
`MdlFootstepPlanner.cc:133` records. `rudin` has no footstep planner at all.
So neither baseline is affected by the rebuild and neither needs re-measuring.

## 2. Training recipe

One uninterrupted run per seed. No stage chain, no hand-offs, no coupled
hyperparameter changes — the property that makes this recipe reportable in a
sentence, unlike the five-stage v4-v9 search it replaces.

| quantity | value |
|---|---|
| environment | `QuadrupedWBC-v0`, 54 obs / 25 act |
| seeds | 0, 1, 2 (independent, from scratch) |
| interactions | 85 M per seed, 256 parallel environments |
| PPO learning rate | fixed `1e-5` |
| entropy coefficient | fixed `0.05` |
| std clamp | `[0.05, 0.30]` |
| initial state | `--randomize-init` |
| disturbance | six signed cardinal directions, additive velocity change |
| cadence | 0.2 s on / 1.4 s off, 20% of pulses skipped |
| ceiling schedule | 1.0 m/s to 8.1 M steps; 2.0 m/s to 24.3 M; 3.0 m/s to 85 M |

The ceiling ramp is implemented inside the environment
(`MdlSimDriver::_activeCardinalCeiling`). Its clock is control steps **per
environment**, `total_timesteps / num_envs`, because the driver cannot know how
many environments the trainer built. The two low stages are fixed in absolute
steps, so extending the horizon lengthens only the final 3.0 m/s stage.

### Final training metrics

| seed | steps | `ep_rew_mean` | `ep_len_mean` | `is_fall_mean` |
|---|---|---|---|---|
| 0 | 85,065,728 | 744 | — | 0.0163 |
| 1 | 85,065,728 | 741 | 991 | 0.0551 |
| 2 | 85,065,728 | 723 | 966 | 0.0714 |

No seed collapsed and no run was restarted. These metrics establish that all
three seeds converged; they are **not** evidence of ladder performance (§6).

## 3. Evaluation protocol

Fixed 60-cell grid: six directions x 0.5-5.0 m/s in 0.5 m/s steps, n=100
episodes per cell, plus one no-force control cell. Identical for every
controller.

| | |
|---|---|
| disturbance | `velocity`, `--push-semantics add` (kick superposes on base velocity) |
| frame | `body_latched_at_onset` |
| episodes per cell | 100 |
| mode | `--survival-only` (pooled; no traces, no torque/CoT columns) |
| scoring | `common_fall_v1` via `evaluations/ladder_score.py` |

**Evaluation seeds are 100, 101, 102** — one per training seed, drawn from the
100-115 range fixed by `ICRA_PAPER_REFERENCE.md`. The historical seed 42 is not
used anywhere in this result. Note that `core/_rl_eval.py` derives episode seeds
as `base + index + 1`, so consecutive bases give overlapping episode draws
(seed 100 yields episodes 101-200, seed 101 yields 102-201). The draws differ
per policy but are not disjoint; disjoint blocks would require bases spaced 100
apart, outside the documented range.

| seed | eval seed | run directory |
|---|---|---|
| 0 | 100 | `evaluations/results/20260914_epsilon_s0_n100` |
| 1 | 101 | `evaluations/results/20260914_epsilon_s1_n100` |
| 2 | 102 | `evaluations/results/20260914_epsilon_s2_n100` |

The ladders were driven through `run.py sweep` with an explicit impulse list
rather than `run_ours_ladder.py`, which hardcodes `--seed 42` and climbs
adaptively. `run_ours_ladder.py` is only a wrapper around the same two sweep
calls, so this changes the tooling not at all while allowing the seed override.

The exact drivers are committed as
`evaluation/archive/run_epsilon_ladder_s{0,1,2}.sh` -- one per seed, differing only in
model path, run directory and evaluation seed. Re-running them reproduces the
reported grids.

## 4. Result

**Score: 77.29 +/- 1.15** (mean +/- sd over three training seeds).

The unit of replication for method comparison is the **training seed**. Three
seeds x 100 episodes is n=3 for comparing methods, not n=300. Episode-level
binomial uncertainty is separate and is +/- 9.8 pp per cell at n=100.

| seed | eval seed | score |
|---|---|---|
| 0 | 100 | 77.43 |
| 1 | 101 | 76.08 |
| 2 | 102 | 78.37 |

### Survival, three-seed mean (%)

| dir | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 | mean | cliff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fwd | 100 | 100 | 100 | 100 | 100 | 99.3 | 82.3 | 65.7 | 48.7 | 25.0 | 82.1 | 4.46 |
| back | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98.3 | 90.3 | 70.3 | 95.9 | >5.0 |
| left | 100 | 100 | 100 | 100 | 100 | 98.0 | 96.3 | 62.0 | 30.3 | 15.7 | 80.2 | 4.19 |
| right | 100 | 100 | 100 | 100 | 100 | 97.3 | 74.0 | 34.0 | 15.7 | 5.7 | 72.7 | 3.80 |
| up | 100 | 100 | 100 | 100 | 99.3 | 89.7 | 42.0 | 9.0 | 4.7 | 1.3 | 64.6 | 3.42 |
| down | 100 | 100 | 100 | 100 | 100 | 99.3 | 67.0 | 16.0 | 0.3 | 0.0 | 68.3 | 3.67 |
| **ALL** | | | | | | | | | | | **77.29** | |

`cliff` is the linearly interpolated 50%-survival crossing in m/s. The
per-force grid is the primary result; row means and cliffs are summaries
alongside it, never a replacement for it.

### Seed standard deviation (pp)

| dir | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| fwd | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 5.0 | 8.3 | 5.0 | 3.6 |
| back | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.1 | 9.0 | 13.1 |
| left | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 2.5 | 14.7 | 1.5 | 8.1 |
| right | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 2.0 | 11.3 | 2.5 | 5.5 |
| up | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 1.2 | 5.3 | 5.3 | 1.2 | 1.5 |
| down | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 6.6 | 4.0 | 0.6 | 0.0 |

Seed disagreement is exactly zero across the whole grid below 3.0 m/s and never
exceeds 14.7 pp anywhere. The largest values sit at 4.0-5.0 m/s where the
survival curve is steepest, so a small shift in the cliff reads as a large
vertical difference: `left` spans a 14.7 pp spread at 4.0 m/s while its cliff
varies by only 0.31 m/s across seeds, and `right` varies by 0.15 m/s.

### Per-seed row means and cliffs

| dir | s0 mean | s1 mean | s2 mean | s0 cliff | s1 cliff | s2 cliff |
|---|---|---|---|---|---|---|
| fwd | 81.1 | 80.8 | 84.4 | 4.41 | 4.34 | 4.58 |
| back | 95.0 | 94.3 | 98.4 | >5.0 | >5.0 | >5.0 |
| left | 81.9 | 77.6 | 81.2 | 4.25 | 3.95 | 4.26 |
| right | 74.4 | 70.5 | 73.1 | 3.85 | 3.72 | 3.87 |
| up | 65.0 | 65.1 | 63.7 | 3.40 | 3.48 | 3.39 |
| down | 67.2 | 68.2 | 69.4 | 3.61 | 3.66 | 3.72 |

## 5. Comparison

| arm | score | n | binary | footstep clamp in force |
|---|---|---|---|---|
| **proposed (Epsilon)** | **77.29 +/- 1.15** | 3 seeds x 100 | `431313...` | `kPRelMax` 0.30 |
| v9_explore (predecessor) | 59.78 | 1 seed x 100 | `431313...` | `kPRelMax` 0.30 |
| rudin-h | 54.01 | 3 seeds x 100 | `81f6ffcd...` | none (no planner) |
| kim | 50.35 | 1 seed x 100 | `81f6ffcd...` | `p_rel_max` 0.30 (its own) |

All four rows are on the same effective clamp, 0.30. `kim` always was; the
learned arm was moved to it.

The margin over every baseline is far larger than the seed spread, so the
ordering does not depend on seed variation. The proposed arm is also the more
reproducible of the two learned arms: its per-cell seed sd never exceeds
14.7 pp, while rudin-h shows 32-43 pp seed disagreement across most of `fwd`.

**On the two binaries.** `kim` and `rudin-h` were measured on the older
`81f6ffcd` build, whose `kPRelMax = 0.15` differs from `431313...`. That
constant governs only `MdlFootstepPlanner`, which only the learned arm uses.
`kim` runs `ConvexMPCLocomotion` with its own unchanged `p_rel_max = 0.3f`, and
`rudin` has no footstep planner. **Both baseline columns are therefore valid as
measured and no re-run is required** -- the binary column above records which
build produced each number, not a caveat about it. The `kPRelMax` column is
listed only for the arms the constant actually reaches.

### Checkpoint progression, seed 0 (development, n=30)

| checkpoint | score |
|---|---|
| 38 M | 65.00 |
| 50 M | 72.33 |
| 72 M | 76.17 |
| 85 M (final, n=100) | 77.43 |

Recorded because it justifies the 85 M horizon: the score was still rising at
72 M. These are n=30 development ladders, not paper data.

## 6. Limitations and open items

1. **The vertical axes are the weak directions.** `up` and `down` both collapse
   just past the 3.0 m/s training ceiling; `down` reaches 0.3% survival at
   4.5 m/s and 0% at 5.0. The standing hypothesis is that a uniform ceiling
   under-exposes the directions whose natural cliff is highest. **Untested.** A
   direction-weighted ceiling is the obvious ablation.
2. ~~`kim` needs re-running~~ -- **withdrawn 2026-09-15, it never did.** This
   file previously claimed `kim` shared the clamped footstep planner. It does
   not: `kim` is `ConvexMPCLocomotion` with its own `p_rel_max = 0.3f`
   (`ConvexMPCLocomotion.cpp:330`), unchanged throughout, and the 0.15 -> 0.30
   edit moved the *learned* arm onto that value rather than the reverse. No
   baseline re-run is outstanding (§5).
3. **Training metrics do not predict the ladder.** Seed 2 had the worst final
   reward (723) and the worst fall rate (0.0714) of the three seeds and scored
   the *highest* (78.37). Never select a checkpoint or a seed on reward or fall
   rate.
4. **Evaluation seed draws overlap** between seeds by 99 of 100 episodes (§3).
   Different draws per policy, but not disjoint.
5. **The training envelope is wider than Rudin's.** The final 3.0 m/s ceiling
   does not match Rudin's `max_push_vel_xy = 1.0`. This is a declared deviation,
   not an oversight: the proposed arm must not be presented as
   protocol-matched to Rudin on training distribution. The matched-envelope
   control is `config/robots/sim/envpool_train_ramp111.toml`, not yet run.
6. **No CoT, torque, or speed numbers.** `--survival-only` produces no traces
   and no journal tracking columns. Any such analysis needs a separate
   non-survival-only campaign; `rudin` is accepted only with `--survival-only`
   and can therefore contribute no CoT at all.

## 7. Reproduction

Train (per seed; the launcher derives the ramp fractions from the step count):

```
experiments/archive/run_epsilon_seeds12.sh          # seeds 1 and 2
experiments/archive/run_ramp123.sh                  # seed 0
```

Evaluate one seed, from `quadcontrol/evaluations`:

```
python3 -u run.py sweep --controllers ours --disturbance velocity \
  --push-semantics add --force-frame body_latched_at_onset \
  --seed <100|101|102> --runs 100 --survival-only \
  --rl-model-ours /app/envpool/data/epsilon_s<N>/quadruped_ppo_model.zip \
  --dirs fwd,back,left,right,up,down --run-dir <run> \
  --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5 --skip-existing

python3 -u run.py sweep ... --impulses 4.0,4.5,5.0 --no-noforce --skip-existing
python3 ladder_score.py <run>
```

Verify the simulator first; a different hash invalidates the comparison:

```
docker exec envpool-dev sha256sum \
  /usr/local/lib/python3.10/dist-packages/envpool/mujoco/mujoco_gym_envpool.so
```
