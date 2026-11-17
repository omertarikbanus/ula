# The baseline, and its protocol sensitivity

Two independent measurements of the same controller exist. They agree on five
directions and disagree sharply on one. This page records both and explains
which to use.

## The preserved baseline

**Source:** `evaluations/analysis/baselines/wbic_20260907/`
**Design:** 8 rungs per direction, 50 episodes per cell, **400 episodes per
direction**, `randomize_init = True`.
Copied here as `../../data/preserved_baseline_j50.csv`.

| direction | J50 (N·s) | 95% CI | informative rungs |
|---|---|---|---|
| fwd | 47.46 | [45.49, 49.74] | 3 |
| back | 62.61 | [60.03, 65.22] | 4 |
| left | **17.43** | [12.24, 21.31] | 6 |
| right | 20.30 | [16.11, 23.59] | 6 |
| up | 40.85 | [38.82, 42.85] | 3 |
| down | 88.30 | [86.15, 90.59] | 2 |

## The matched re-measurement

From `../j50_ladder/`: 7 rungs, **128 episodes per cell**, nominal
initialisation, otherwise the same protocol used for the learned policies.

| direction | preserved (randomised init) | matched (nominal init) | change |
|---|---|---|---|
| fwd | 47.46 | 46.4 | −2% |
| back | 62.61 | 66.5 | +6% |
| **left** | **17.43** | **24.5** | **+41%** |
| right | 20.30 | 21.4 | +5% |
| up | 40.85 | 39.9 | −2% |
| down | 88.30 | 91.5 | +4% |

## Reading this

**The preserved baseline is protocol-robust on five of six axes and is not on
the sixth.** Five directions reproduce within 6%, which is inside the combined
interval width. Left moves by 41%, far outside it.

Randomised initialisation perturbs the state the robot is in when the push
lands. Lateral pushes are evidently far more sensitive to that perturbation
than pushes on any other axis — plausibly because the baseline's lateral
margin is the smallest of the six (its lateral J50 is the lowest by a factor
of two), so a given perturbation consumes proportionally more of it. That
mechanism is a conjecture; the sensitivity itself is measured.

**Which to use.** For any comparison against a learned policy, use the matched
measurement. Mixing them produced the withdrawn 2.16× lateral claim
(`../../deprecated/README.md`). The preserved baseline remains useful as an
independent 400-episode-per-direction confirmation on the other five axes.

## The baseline is not a strawman

Three points worth making explicitly in a paper, because a reviewer will ask:

1. **It is the same controller the policy sits on top of.** The residual
   modifies this stack's inputs; this stack still computes the torques
   (`00_system/residual_formulation.md`). A weak baseline would weaken the
   residual result too.
2. **It survives 128/128 undisturbed episodes** in the no-force control.
3. **It wins in two of six directions** in J50 terms (forward and backward
   against both policies) and is tied in a third. A tuned strawman does not
   behave that way.
