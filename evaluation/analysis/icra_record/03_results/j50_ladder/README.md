# Principal result — shared impulse ladder, 128 episodes per cell

**Source run:** `quadcontrol/evaluations/results/20260909_j50_ladder/`
**Driver:** `task1.py` (archived in this record under `scripts/`)
**Executed:** 2026-09-08 20:48 → 2026-09-09 10:52, **14.1 h wall clock**
**Integrity:** 127 cells (42 force cells × 3 controllers, + 1 no-force
control), **every cell at exactly 128 episodes**, zero cell failures, 6
simulator timeouts across ~16,250 episodes (retried by the runner).

## Design

Three controllers — the WBIC baseline and two learned policies — measured on
**one shared impulse ladder per direction**, so their survival curves overlay
directly and cell-by-cell hypothesis tests are possible. Prior runs gave each
controller its own ladder, which permitted only interpolated comparison.

Protocol: nominal initialisation (`--no-randomize-init`), seed 42,
`body_latched_at_onset`, onset after 3 gait cycles, `phase_window_v2` scoring.
Full axis list in `../../02_protocol/comparability.md`.

Ladder placement was chosen from a 32-episode pilot to bracket each
direction's crossing. **The left and right ladders are disjoint** (left
10–46 N·s, right 12–48 N·s), so no lateral cell is shared between the two
directions and left-versus-right statements from this run rest on
interpolation only. This is a design defect for the symmetry question and is
addressed by the separate run in `../lr_symmetry/`.

## Raw survival counts

| direction | impulse (N·s) | WBIC | gamma5@4M | gamma7 |
|---|---|---|---|---|
| FWD | 30 | 128/128 | 128/128 | 119/128 |
| FWD | 38 | 93/128 | 90/128 | 67/128 |
| FWD | 44 | 72/128 | 95/128 | 54/128 |
| FWD | 47 | 62/128 | 51/128 | 45/128 |
| FWD | 51 | 42/128 | 28/128 | 46/128 |
| FWD | 57 | 7/128 | 24/128 | 32/128 |
| FWD | 64 | 0/128 | 31/128 | 15/128 |
| BACK | 45 | 116/128 | 120/128 | 87/128 |
| BACK | 55 | 104/128 | 104/128 | 68/128 |
| BACK | 62 | 98/128 | 76/128 | 27/128 |
| BACK | 66 | 67/128 | 49/128 | 9/128 |
| BACK | 71 | 35/128 | 27/128 | 13/128 |
| BACK | 78 | 28/128 | 6/128 | 5/128 |
| BACK | 88 | 1/128 | 1/128 | 1/128 |
| LEFT | 10 | 128/128 | 128/128 | 128/128 |
| LEFT | 16 | 88/128 | 128/128 | 128/128 |
| LEFT | 22 | 77/128 | 116/128 | 128/128 |
| LEFT | 28 | 46/128 | 106/128 | 109/128 |
| LEFT | 34 | 40/128 | 95/128 | 68/128 |
| LEFT | 40 | 24/128 | 48/128 | 0/128 |
| LEFT | 46 | 7/128 | 1/128 | 0/128 |
| RIGHT | 12 | 125/128 | 128/128 | 128/128 |
| RIGHT | 18 | 94/128 | 111/128 | 128/128 |
| RIGHT | 24 | 41/128 | 90/128 | 128/128 |
| RIGHT | 30 | 45/128 | 84/128 | 113/128 |
| RIGHT | 36 | 14/128 | 67/128 | 85/128 |
| RIGHT | 42 | 10/128 | 26/128 | 16/128 |
| RIGHT | 48 | 11/128 | 0/128 | 0/128 |
| UP | 30 | 123/128 | 128/128 | 128/128 |
| UP | 35 | 94/128 | 118/128 | 125/128 |
| UP | 39 | 76/128 | 87/128 | 91/128 |
| UP | 43 | 25/128 | 39/128 | 33/128 |
| UP | 47 | 58/128 | 9/128 | 5/128 |
| UP | 52 | 9/128 | 1/128 | 0/128 |
| UP | 58 | 1/128 | 0/128 | 0/128 |
| DOWN | 70 | 128/128 | 128/128 | 128/128 |
| DOWN | 80 | 119/128 | 128/128 | 128/128 |
| DOWN | 88 | 85/128 | 128/128 | 128/128 |
| DOWN | 96 | 37/128 | 105/128 | 128/128 |
| DOWN | 104 | 3/128 | 50/128 | 72/128 |
| DOWN | 112 | 0/128 | 10/128 | 34/128 |
| DOWN | 122 | 0/128 | 0/128 | 0/128 |

The no-force control scored **128/128** for the baseline, confirming that
nominal locomotion is not itself marginal at this protocol.

Machine-readable: `../../data/survival_cells.csv` (adds Wilson intervals per
cell).

## J50 with bootstrap intervals

J50 is the impulse at 50% survival by linear interpolation of the first
downward crossing; intervals are 4000-replicate bootstrap (see
`../../02_protocol/statistics.md`).

The **gamma5@4M ratio is the reported one**. The gamma7 column is a second
seed (S7), not an alternative headline: a per-direction maximum across the two
would be a property of neither.

| direction | WBIC | **gamma5@4M** | **ratio** | gamma7 | (gamma7 ratio) |
|---|---|---|---|---|---|
| left | 24.5 [22.5, 26.1] | **38.0** [37.0, 39.2] | **1.55×** | 34.4 [33.2, 35.1] | 1.40× |
| right | 21.4 [20.6, 22.3] | **36.4** [34.1, 37.6] | **1.70×** | 37.8 [37.1, 38.4] | 1.77× |
| down | 91.5 [90.1, 92.7] | **102.0** [100.9, 103.4] | **1.11×** | 105.7 [103.6, 107.3] | 1.16× |
| up | 39.9 [39.2, 40.5] | **40.9** [40.3, 41.5] | **1.02×** | 40.9 [40.3, 41.3] | 1.02× |
| fwd | 46.4 [43.5, 48.2] | **46.1** [45.6, 46.8] | **0.99×** | 39.4 [37.0, 44.0] | 0.85× |
| back | 66.5 [65.2, 67.7] | **63.8** [62.3, 65.1] | **0.96×** | 55.7 [52.5, 57.1] | 0.84× |

The left ratio here is 1.55×; the shared lateral ladder gives 1.75× for the
same policy on the same underlying curve, because the *baseline's* left J50
moves with rung placement. See S1 and `../lr_symmetry/`.

Machine-readable: `../../data/j50.csv`.

**The upward J50 for the baseline is not a valid summary** — that curve is
non-monotone (see below), so 39.9 is merely the first crossing.

## The tail result — where J50 is misleading

At impulses where the baseline is at or below 10% survival, the policies are
frequently far from dead. Fisher's exact test, no multiplicity correction:

| direction | impulse | WBIC | policy | p |
|---|---|---|---|---|
| fwd | 64 N·s | **0/128** | gamma5@4M 31/128 (24%) | 1.2e-10 |
| fwd | 64 N·s | **0/128** | gamma7 15/128 (12%) | 4.0e-05 |
| fwd | 57 N·s | 7/128 (5%) | gamma7 32/128 (25%) | 1.7e-05 |
| fwd | 57 N·s | 7/128 (5%) | gamma5@4M 24/128 (19%) | 1.8e-03 |
| down | 104 N·s | 3/128 (2%) | gamma7 72/128 (56%) | 6.5e-24 |
| down | 104 N·s | 3/128 (2%) | gamma5@4M 50/128 (39%) | 2.6e-14 |
| down | 112 N·s | **0/128** | gamma7 34/128 (27%) | 9.3e-12 |
| down | 112 N·s | **0/128** | gamma5@4M 10/128 (8%) | 1.6e-03 |
| right | 42 N·s | 10/128 (8%) | gamma5@4M 26/128 (20%) | 6.4e-03 |

The forward direction is the important case. **gamma5@4M's forward J50 is
statistically indistinguishable from the baseline's — 46.1 against 46.4 — yet
at 64 N·s the baseline fails all 128 episodes and the policy survives 31 of
them.** The forward curve does not translate; it *flattens*: the policy holds
22%, 19%, 24% across 51–64 N·s while the baseline falls 33% → 5% → 0%.

`right 42 N·s` at p = 0.0064 would not survive a Bonferroni correction over
these 10 tests and should be treated as suggestive only.

Machine-readable: `../../data/tail_tests.csv`.

## Monotonicity — a baseline-only anomaly

Survival must fall as impulse rises. Testing every adjacent rung for a *rise*:

| controller | upward steps | significant |
|---|---|---|
| WBIC | 3 of 36 | **1** |
| gamma5@4M | 2 of 36 | 0 |
| gamma7 | 2 of 36 | 0 |

The one significant reversal is **WBIC, up, 43 → 47 N·s: 25/128 (20%) →
58/128 (45%), p < 1e-4**. The four other reversals are consistent with
sampling noise (p = 0.36 to 1.00).

Ruled out as explanations:

- **Force delivery.** The audit is exact at both rungs — 215.0000 N and
  235.0000 N, identical 0.200 s duration, identical 3.824 s onset, both
  `status: validated`.
- **State accumulation across the serial run.** Each baseline episode runs in
  a freshly spawned `./sim.sh` process (`core/runner.py:113`), 128 per cell.
  Nothing carries over.

What does change is the **failure mode**. Median absolute peak roll among
failing episodes:

| impulse | 35 | 39 | 43 | 47 | 52 |
|---|---|---|---|---|---|
| median \|peak roll\| (rad) | 1.75 | 1.37 | **0.31** | **0.46** | 1.12 |

Roll-dominated tip-overs at low and high impulse; something structurally
different in between. Two modes trade places and the survival curve is their
sum.

**Working hypothesis, not established:** sensitivity of the baseline's
discrete contact schedule to the gait phase at which contact is re-established
after an upward disturbance. An upward push unloads the feet, and heavier
pushes keep them unloaded longer, shifting the re-contact phase. Median
failure time moves 1.35 s → 1.49 s between the two cells, roughly a
half gait period (0.2 s) apart — consistent, but far from proof. Confirming it
requires a phase-swept experiment that has not been run.

Machine-readable: `../../data/monotonicity_violations.csv`.
