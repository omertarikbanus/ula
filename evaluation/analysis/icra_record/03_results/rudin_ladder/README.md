# Rudin et al. — end-to-end RL on the shared ladder

**Run:** `evaluations/results/20260911_rudin_ladder`, 2026-09-11, **34.6 min**,
43 cells (42 force + 1 no-force control), 128 episodes each, zero cell failures.
**Driver:** `../../scripts/rudin_ladder.py` · **Analysis:**
`../../scripts/rudin_analyze.py` · **Raw:** `../../data/raw/rudin_ladder/`
**Checkpoint:** `model_1500.pt`, sha256 `33e8bb8b6b…` (`../../models/`)
**Training:** `../../01_training/rudin_recipe.md`

The third arm of the comparison: a standard end-to-end RL locomotion policy
(`unitree_rl_gym`'s Go2 recipe, reproduced exactly, `rsl_rl` v1.0.2) that outputs
joint positions directly, with no model-based controller underneath. It is the
"would this have happened anyway?" control for the residual method.

**Control gate:** 128/128 with no applied force.

## Comparability — and the one place it breaks

Identical ladder, seed (42), nominal init, onset schedule and z-band scoring as
`../j50_ladder/`, so every cell pairs episode-for-episode with the Kim and Ours
cells already measured. Two differences are **not** cosmetic:

**1. This arm runs on a weaker robot.** The recipe clips joint torque at the Go2
URDF efforts, and `quadruped_pd.h:380` applies them by overwriting MuJoCo's
actuator force range. The calf limit is **35.55 N·m against the 45.43 N·m the
other two arms use** — a 22% weaker knee — while abad and hip match at 23.7 N·m.
The override is inside `InitJointPD`, so it touches this arm only.

This is a difference in the *plant*, not in the controller, and it is the most
serious threat to the three-arm comparison. It is not a porting error — 35.55 N·m
is what the recipe specifies — but it means a reader cannot attribute this arm's
result to end-to-end RL alone. The knee-dominated directions are exactly where
this arm collapses (forward, downward), which is suggestive and unresolved. **The
clean experiment is to re-run this arm at 45.43 N·m**, ~35 min of compute, and
report both. Until that is done, no causal claim about method-versus-method is
licensed in the sagittal or downward directions.

**2. Episode termination differs.** `_rl_eval.py:202` builds this arm's
environment with `terminate_when_unhealthy=False` unconditionally, so its
episodes always run the full 5.5 s window, while the residual arms' episodes end
at the z-band boundary (at fwd 64 N·s, 97 of 128 Ours episodes ended early).
Under a one-strike rule this changes no z-band verdict — limitation L5 — so the
survival comparison stands. It does mean `cell_meta.json`'s
`run_past_unhealthy: false` misdescribes this arm's cells.

Training-side deviations the recipe forces (50 Hz control against 100 Hz,
training friction 0.75–1.125 against an evaluation at 0.60, observation noise,
`push_robots`, flat terrain against the recipe's rough) are listed in
`../../01_training/rudin_recipe.md` and must be declared in the paper.

## Two scoring rules, and they disagree in both directions

This arm is scored two ways over the same episodes:

- **z-band** — this record's shared rule, `0.20 ≤ z ≤ 0.75` for the whole window.
  The rule every arm is scored under, and **the primary result**.
- **legged_gym fall rule** — the recipe's own termination (base contact,
  `|pitch| > 1.0`, `|roll| > 0.8`), evaluated post-hoc over the same full window.
  Recorded per episode in `force_audit.json`.

Both rules observe every episode to the end, so the pair is a clean sensitivity
check rather than a censored one.

They disagree **in opposite directions on different axes**, which is why neither
alone is a safe summary:

| axis | disagreement | reading |
|---|---|---|
| left / right, low impulse | z-band **under**-credits (left 10 N·s: 81/128 z-band vs 128/128 fall) | the arm walks at 0.207 m, 7 mm above the 0.20 m floor, so a shallow dip scores as a failure without a fall |
| up, high impulse | z-band **over**-credits (up 58 N·s: 79/128 z-band vs 2/128 fall) | an upward push tips the robot while its base stays inside the band — exactly the blind spot `../../02_protocol/survival_definition.md` warns about |

The lateral case is an artifact of this arm's stance height meeting our band. The
upward case is a genuine failure the height band cannot see. **Report both rules
for this arm, or the upward result is wrong by 77 episodes.**

## Raw survival counts

z-band / legged_gym fall rule, of 128.

| direction | impulse | Kim et al. | Ours | Rudin et al. | Rudin, fall rule |
|---|---|---|---|---|---|
| FWD | 30 | 128 | 128 | 0 | 4 |
| FWD | 38 | 93 | 90 | 0 | 0 |
| FWD | 44 | 72 | 95 | 0 | 0 |
| FWD | 47 | 62 | 51 | 0 | 0 |
| FWD | 51 | 42 | 28 | 0 | 0 |
| FWD | 57 | 7 | 24 | 0 | 0 |
| FWD | 64 | 0 | 31 | 0 | **51** |
| BACK | 45 | 116 | 120 | 128 | 128 |
| BACK | 55 | 104 | 104 | 128 | 128 |
| BACK | 62 | 98 | 76 | 122 | 128 |
| BACK | 66 | 67 | 49 | 115 | 128 |
| BACK | 71 | 35 | 27 | 77 | 128 |
| BACK | 78 | 28 | 6 | 38 | 117 |
| BACK | 88 | 1 | 1 | 2 | 83 |
| LEFT | 10 | 128 | 128 | 81 | 128 |
| LEFT | 16 | 88 | 128 | 82 | 128 |
| LEFT | 22 | 77 | 116 | 108 | 128 |
| LEFT | 28 | 46 | 106 | 112 | 128 |
| LEFT | 34 | 40 | 95 | 48 | 56 |
| LEFT | 40 | 24 | 48 | 34 | 43 |
| LEFT | 46 | 7 | 1 | 17 | 27 |
| RIGHT | 12 | 125 | 128 | 107 | 128 |
| RIGHT | 18 | 94 | 111 | 96 | 128 |
| RIGHT | 24 | 41 | 90 | 69 | 128 |
| RIGHT | 30 | 45 | 84 | 18 | 29 |
| RIGHT | 36 | 14 | 67 | 0 | 0 |
| RIGHT | 42 | 10 | 26 | 0 | 0 |
| RIGHT | 48 | 11 | 0 | 0 | 0 |
| UP | 30 | 123 | 128 | 117 | 128 |
| UP | 35 | 94 | 118 | 128 | 128 |
| UP | 39 | 76 | 87 | 128 | 128 |
| UP | 43 | 25 | 39 | 128 | 128 |
| UP | 47 | 58 | 9 | 106 | 121 |
| UP | 52 | 9 | 1 | 114 | 66 |
| UP | 58 | 1 | 0 | 79 | 2 |
| DOWN | 70–122 | 128→0 | 128→0 | **0 at every rung** | 0 |

Machine-readable: `../../data/three_arm_cells.csv` (adds Wilson intervals and the
n=100 subset in `three_arm_cells_n100.csv`).

## J50 — and why three of six directions have none

| direction | Kim et al. | Ours | Rudin et al. | Rudin, fall rule |
|---|---|---|---|---|
| fwd | 46.40 [43.49, 48.25] | 46.11 [45.63, 46.81] | **< 30** | **< 30** |
| back | 66.47 [65.22, 67.76] | 63.78 [62.25, 64.95] | **73.33** [71.42, 74.71] | **> 88** |
| left | 24.52 [22.57, 26.07] | **37.96** [37.00, 39.16] | 32.50 [31.83, 33.43] | 33.33 [32.63, 34.77] |
| right | 21.40 [20.59, 22.30] | **36.44** [34.12, 37.69] | 24.59 [23.00, 25.56] | 27.88 [27.56, 28.31] |
| up | 39.94 [39.08, 40.52] | 40.92 [40.28, 41.55] | **> 58** | 52.19 [51.32, 53.04] |
| down | 91.50 [90.12, 92.75] | **101.96** [100.92, 103.48] | **< 70** | **< 70** |

**The ladder was placed to bracket Kim and Ours, not this arm.** Forward and
downward it is already below 50% at the lowest rung; upward it is still above
50% at the highest. Those three entries are censoring bounds, not measurements,
and **no J50 ratio may be computed for them**. Fixing this costs ~15 min: extend
the forward ladder below 30 N·s, the downward below 70, and the upward above 58.
Until then the honest presentation upward and sagittally is the curve, not a
scalar — the same argument this record already makes for the baseline's
non-monotone upward curve (claim N4).

Machine-readable: `../../data/three_arm_j50.csv`, with the n=100 subset in
`three_arm_j50_n100.csv`. Both reproduce the published Kim and Ours values in
`../../data/j50.csv` exactly; `rudin_analyze.py` asserts this on every run, so a
drift in the estimator or the raw data fails loudly.

**Do not use `evaluations/j50.py` for any of this.** Its Firth-logistic fitter
(fixed initial guess, no step control; `docs/OPEN_ITEMS.md`) does not converge on
this data, and `evaluations/analysis/j50_table.csv` — regenerated 2026-09-11 with
this arm included — disagrees with the record on **both** other arms as well:
Kim left 25.98 against 24.52, Kim right 24.45 against 21.40, Ours right 32.92
against 36.44, and Ours down 17.77 with a CI of [15.93, 102.91] against 101.96.
`evaluations/analysis/fig_j50.*` and `fig_survival_curves.*` are derived from it
and carry the same error. That file is a competing, wrong table sitting in the
repository; it should be regenerated or deleted before submission.

## Per-cell tests

Fisher exact, Holm-corrected over the 42 cells of each comparison
(`../../data/three_arm_cell_tests.csv`). Cells where Rudin et al. is
significantly better / worse / not significant, of 7 per direction:

| direction | vs Kim et al. | vs Ours |
|---|---|---|
| fwd | 0 / 5 / 2 | 0 / 7 / 0 |
| back | **5** / 0 / 2 | **5** / 0 / 2 |
| left | 2 / 1 / 4 | 1 / 3 / 3 |
| right | 1 / 5 / 1 | 0 / 4 / 3 |
| up | **6** / 0 / 1 | **6** / 1 / 0 |
| down | 0 / 4 / 3 | 0 / 6 / 1 |

This correction is stricter than the rest of the record, which applies none
(limitation L6).

## What this arm shows

**It is not a weak policy.** It reached mean episode length 1001 of 1000 and
0.957 of maximum linear-velocity tracking; it walks. Its ladder result is a
statement about push recovery, not about failed training.

**It is strongest backward and upward, and collapses forward and downward.**
Backward it beats both other arms at 5 of 7 rungs; upward it survives 128/128 at
43 N·s where Kim takes 25 and Ours 39 — though the fall rule shows much of the
upward advantage is the height band failing to see a tip-over. Forward it
survives no episode at any rung under the z-band, and downward not one episode at
70 N·s, where both other arms are at 128/128.

**The forward and downward collapse is confounded** with the 22% weaker knee. It
is also the direction in which the arm is furthest off-distribution: it was
trained against `push_robots` velocity kicks, never against impulses of this size.

**Ours beats it where the paper's claim lives.** Laterally, Ours is ahead at
37.96/36.44 against 32.50/24.59, and significantly better in 7 of 14 lateral
cells. The residual method is not merely reproducing what an end-to-end policy
would have done.

## Open — the forward fall-rule reversal

Under the fall rule, forward survival runs **4, 0, 0, 0, 0, 0, 51** of 128 across
30 → 64 N·s. Survival rising from 0 to 51 episodes under a push twice as large is
not physical, and it is not a truncation artifact — all 128 episodes in both
cells ran the full window. Every one of those 51 episodes also failed the z-band,
so the primary result is unaffected.

The parallel is claim O2, the baseline's non-monotone upward curve, which is also
unexplained. Plausible but untested: a large forward push produces a ballistic
phase and a recovery, while a moderate one produces a stumble that ends in base
contact. **Not established.** Do not report the forward fall-rule column as a
result until this is explained; report the z-band column, which is monotone
(0 everywhere).
