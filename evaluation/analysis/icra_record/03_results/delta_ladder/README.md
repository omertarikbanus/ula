# Delta on the shared ladder

**Run:** `evaluations/results/20260910_delta_ladder`, 2026-09-10, 37.9 min,
43 cells, 128 episodes each, zero failures.
**Driver:** `../../scripts/delta_ladder.py` · **Analysis:**
`../../scripts/delta_analyze.py` · **Raw:** `../../data/delta_analysis.txt`,
`../../data/delta_cells.csv`

Delta is an **architecture variant, not the paper's controller**. gamma5@4M
remains that (see the record README). Delta is reported here because it is the
only variant measured on this ladder that changes the *shape* of the result
rather than its size, and because one of its findings revises claim S4.

## What Delta is

Same environment, dynamics, rewards, commands and controller stack as gamma5.
The single change is an **asymmetric actor-critic**: the critic additionally
receives seven simulator-truth values — the applied world-frame force (3) and
MuJoCo's physical foot contacts (4) — raising the observation to 61. The actor
still receives the same 54 and is structurally incapable of reading the rest
(`AsymmetricMlpExtractor.forward_actor` is `policy_net(features[..., :54])`).

**This is not test-time cheating.** The privileged values feed the critic during
training only; at evaluation the critic is not run. Delta's actor sees exactly
what gamma5's actor sees. The asymmetry is a variance-reduction device.

Selected checkpoint: 26,000,384 steps, sha256 `1c2c9823a5…`.

## Comparability

Identical ladder, seed (42), nominal init, onset schedule and scoring as
`../j50_ladder/`, so every Delta cell is **paired episode-for-episode** with the
WBIC, gamma5 and gamma7 cells already measured — McNemar applies.

The simulator binary was **not** rebuilt for this run. Delta's 61-dim
checkpoint reaches the 54-dim build by observation padding, which is exact
because its actor ignores 54-60 (measured action delta: 0.0). Every controller
in this comparison therefore ran on the same binary. See
`../../models/README.md`.

**Control gate:** Delta survives **128/128** with no applied force.

**One provenance gap.** This run predates the fix that records `observation_dim`
in `cell_meta.json`, so its cells carry `null` there. The values are
gamma5/gamma7 = 54 and Delta = 61, verifiable from the checkpoints themselves;
runs after 2026-09-10 record it automatically. The gap is metadata only — the
padding is reported in the evaluator's own log line for every cell.

## J50 (N·s), 4000-replicate bootstrap CI

| direction | WBIC | gamma5@4M | Delta | Delta/WBIC | Delta/gamma5 |
|---|---|---|---|---|---|
| fwd | 46.4 | 46.1 [45.6, 46.8] | **49.0** [44.5, 51.8] | 1.06 | 1.06 |
| back | 66.5 | 63.8 [62.2, 65.1] | **67.0** [65.5, 68.1] | 1.01 | 1.05 |
| left | 24.5 | **38.0** [37.1, 39.1] | 33.7 [32.8, 34.7] | 1.38 | 0.89 |
| right | 21.4 | **36.4** [34.1, 37.7] | 34.0 [33.0, 35.5] | 1.59 | 0.93 |
| up | 39.9 | 40.9 [40.3, 41.6] | 41.2 [40.7, 41.9] | 1.03 | 1.01 |
| down | 91.5 | 102.0 [100.9, 103.5] | **104.9** [103.2, 106.2] | 1.15 | 1.03 |

## The trade

Delta and gamma5 are not ordered. They exchange capability along an axis:

- **Delta is better sagittally.** Forward 49.0 vs 46.1, backward 67.0 vs 63.8.
  Paired McNemar confirms it cell-wise: Delta wins fwd 51 N·s (62 vs 28,
  p = 2.4e-05), back 66 (71 vs 49, p = 1.6e-03), back 62 (p = 0.048).
- **gamma5 is better laterally.** Left 38.0 vs 33.7, right 36.4 vs 34.0, and
  the tails are not close: at left 40 N·s gamma5 takes 48/128 and **Delta 0**
  (p = 7.1e-15); at right 42 N·s gamma5 26/128 and **Delta 0** (p = 3.0e-08).

Of 42 paired cells, 19 differ significantly — 10 to Delta, 9 to gamma5. That is
not a small perturbation; the two policies fail in different places.

## Delta does not regress against the baseline anywhere

This is the one respect in which Delta is unambiguously better behaved than
gamma5. Its ratio to WBIC is ≥ 1.0 in all six directions, where gamma5 gives up
capability forward (0.99×) and backward (0.96×).

**State this carefully.** Forward, backward and upward the intervals overlap the
baseline's — these are ties, not wins. The defensible sentence is *"Delta
matches or exceeds the baseline in every direction,"* not *"Delta improves in
all six."* The refuted claim N1 remains refuted for gamma5.

## Tail behaviour: the strongest and the weakest result in the study

Downward at 104 N·s, Delta survives **70/128** against the baseline's 3/128,
p = **6.0e-23** — the largest effect measured anywhere in this project. At
112 N·s, 19/128 against 0/128, p = 1.9e-06.

But laterally Delta is the only controller that is significantly **worse** than
the baseline in a tail cell: left 46 N·s 0/128 vs 7/128 (p = 0.014), right
42 N·s 0/128 vs 10/128 (p = 1.6e-03). Delta does not degrade gracefully
laterally — it cliffs, which is exactly the baseline failure mode the study
criticises. Forward it does show the graded pattern (15/128 at 64 N·s where the
baseline takes none, p = 4.0e-05), though less strongly than gamma5's 31/128.

## Delta revises claim S4

S4 held that the *baseline's* survival curves are non-monotone while the
policies' are not. Delta has a significant reversal: **left 22 → 28 N·s,
101/128 → 124/128, p < 1e-4.** Survival rises by 23 episodes under a 27% larger
push.

Counting significant reversals across all 36 adjacent-rung transitions per
controller:

| controller | rises | significant |
|---|---|---|
| WBIC | 3 | **1** (up 43→47) |
| gamma5@4M | 2 | 0 |
| gamma7 | 2 | 0 |
| Delta | 1 | **1** (left 22→28) |

So non-monotonicity is not a property of model-based control that learning
removes. It is a property that *some* controllers have, on *some* axes, and two
of the four measured here have it. Whatever mechanism produces it — the
gait-phase hypothesis in O2 remains unconfirmed — it is available to learned
policies too. S4 has been narrowed accordingly.

## What this does and does not mean for the paper

gamma5@4M remains the reported controller. Delta belongs in the paper as an
**ablation showing that the critic's information set changes where the residual
helps**, which is a more interesting statement than a leaderboard entry:
privileged critic information moved capability from the lateral axes to the
sagittal ones without touching the actor's inputs, the dynamics or the reward.

The honest caveat is that this rests on **one run of each**. Delta differs from
gamma5 in seed as well as architecture, exactly as gamma7 does (limitation L7),
so "the privileged critic caused the trade" is a hypothesis this record
supports but does not establish. Two Delta seeds would settle it and cost
~80 minutes.
