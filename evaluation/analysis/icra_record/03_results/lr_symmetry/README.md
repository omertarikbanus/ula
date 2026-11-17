# Left/right symmetry on a shared ladder — COMPLETE

**Source run:** `results/20260909_lr_symmetry/`
**Driver:** `../../scripts/lr_sym.py` · **Analysis:** `../../scripts/lr_analyze.py`
**Executed:** 2026-09-09 13:12 → 16:25, **3.21 h**
**Design:** left and right on one identical ladder — 18, 24, 30, 36, 42 N·s —
128 episodes per cell, all three controllers, seed 42, nominal init. 31 cells,
all complete.

## Why this run exists

In the principal ladder the lateral ladders are **disjoint** (left 10–46,
right 12–48 N·s), so no lateral cell was shared between directions and every
left-versus-right statement rested on interpolated J50. This run puts both
directions on identical rungs.

Because every cell in this protocol draws a byte-identical onset schedule, left
episode *i* and right episode *i* share the same initial-condition/disturbance scenario at the same
gait phase, so the comparison is **paired** and McNemar's test applies.

---

## Result 1 — the pipeline is bit-for-bit deterministic

All five right-direction rungs were re-measured here, having already been run
in the principal ladder. Across **15 cells and 1920 episodes**, the re-run
reproduced the original **episode by episode, identically** — not merely the
same totals, the same per-episode outcome vector.

| controller | 18 | 24 | 30 | 36 | 42 |
|---|---|---|---|---|---|
| WBIC | 94/128 | 41/128 | 45/128 | 14/128 | 10/128 |
| gamma5@4M | 111/128 | 90/128 | 84/128 | 67/128 | 26/128 |
| gamma7 | 128/128 | 128/128 | 113/128 | 85/128 | 16/128 |

Every one of these matches the principal ladder exactly.

**This is a strong reproducibility result and should be stated in the paper.**
Given a fixed seed and protocol, the entire stack — the native simulator, the
serial baseline path, and the vectorised RL path — is deterministic. It also
means the 6 simulator timeouts recorded in the principal ladder did not perturb
any outcome.

---

## Result 2 — the baseline is laterally symmetric at the median

| controller | J50 left | J50 right | ratio L/R |
|---|---|---|---|
| **WBIC** | **22.0** | **21.4** | **1.03** |
| gamma5@4M | 38.6 | 36.4 | 1.06 |
| gamma7 | 34.6 | 37.8 | 0.91 |

**The baseline's apparent lateral asymmetry largely disappears on a shared
ladder.** The principal ladder gave left 24.5 against right 21.4, a 14% gap;
measured on identical rungs the gap is 3%.

The difference is **not** a disagreement about the data. Both runs measure the
same underlying survival curve — the re-run proves it is identical — and both
interpolate it correctly. They differ only in where the rungs sit relative to
the 50% crossing. This is limitation **L2** made concrete, and it bounds how
precisely any J50 in this record can be quoted: **roughly ±2 N·s from ladder
placement alone**, on top of the sampling interval.

---

## Result 3 — the baseline's asymmetry is in the tail, not the median

Paired McNemar, discordant pairs only. `*` marks p < 0.05.

| impulse | left | right | discordant (L-only, R-only) | McNemar p |
|---|---|---|---|---|
| 18 N·s | 82/128 | 94/128 | 80 (34, 46) | 0.219 |
| 24 N·s | 55/128 | 41/128 | 42 (28, 14) | 0.044 * |
| 30 N·s | 50/128 | 45/128 | 47 (26, 21) | 0.560 |
| 36 N·s | 31/128 | 14/128 | 41 (29, 12) | **0.012** * |
| 42 N·s | 20/128 | 10/128 | 30 (20, 10) | 0.099 |

The curves **cross**. Right is (non-significantly) better at the lowest rung
and left is better from 24 N·s upward, significantly so at 36 N·s. The baseline
resists a leftward push better in the tail while being marginally worse near
nominal.

This is consistent with the measured pre-push rightward drift of −0.041 m/s
(`../../04_findings/claims.md`, O3) — the drift adds to a rightward push, and
that matters most where margin is thinnest.

Note the discordance counts: at 18 N·s, 80 of 128 paired episodes disagree
between directions even though the marginal rates are close. Marginal
comparison would have missed how much structure is present.

---

## Result 4 — the two policies have opposite, significant lateral asymmetries

| impulse | gamma5@4M L / R | McNemar p | gamma7 L / R | McNemar p |
|---|---|---|---|---|
| 18 | 124 / 111 | 0.0072 * | 128 / 128 | — |
| 24 | 117 / 90 | **0.0001** * | 128 / 128 | — |
| 30 | 105 / 84 | 0.0046 * | 105 / 113 | 0.256 |
| 36 | 89 / 67 | 0.0062 * | 51 / 85 | **<0.0001** * |
| 42 | 32 / 26 | 0.504 | 0 / 16 | **<0.0001** * |

**gamma5@4M is significantly better to the left at four of five rungs.
gamma7 is significantly better to the right at two rungs, including 0/128
against 16/128 at 42 N·s.** Same robot, same protocol, same episodes —
opposite directional biases.

A fixed platform property cannot produce opposite asymmetries in two policies.
These are **learned, policy-specific idiosyncrasies**, and with n = 2 seeds
they cannot be separated from seed noise. Bearing: any per-direction claim
about a *single* policy carries an unquantified idiosyncratic component. The
baseline-versus-policy comparison is unaffected, since it is measured against
the same baseline on both sides.

---

## Revised lateral improvement

**gamma5@4M** against the baseline, both on this shared ladder:

| direction | WBIC | gamma5@4M | ratio |
|---|---|---|---|
| left | 22.0 | 38.6 | **1.75×** |
| right | 21.4 | 36.4 | **1.70×** |

Against the principal ladder's 1.55× and 1.70×. The right figure is stable
across both runs; the left figure moves because the baseline's left J50 moves
with ladder placement.

An earlier version of this table read the right row off *gamma7* (37.8, 1.77×)
while the left row came from gamma5. That mixture made the pair a
per-direction maximum over two models rather than a statement about one, and
it has been removed. gamma7's own lateral figures are in S7.

**Recommended reporting:** lateral improvement is **≈1.7× on both sides**, with
the baseline laterally symmetric, and the ladder-placement sensitivity
disclosed. Quoting a left/right difference in the *baseline* is not supported.
