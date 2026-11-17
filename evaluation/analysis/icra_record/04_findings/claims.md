# Claim ledger

**Read this file first.** It is the authoritative statement of what this study
does and does not support. Where it disagrees with any other file in this
record, or with any earlier document in the repository, **this file wins.**

Every claim is tagged:
- **S** — supported by the 128-episode measurement
- **N** — *not* supported, including claims that were made earlier and are now
  refuted
- **O** — open, measurement in progress or not attempted

All statistics come from `03_results/j50_ladder/` unless stated. Protocol in
`02_protocol/`.

**Reading order.** S1–S8 and N1–N6, O1–O4 are the original ledger, about the
residual method. The third arm's claims were added 2026-09-12 and are kept
together **directly after S8** rather than interleaved by tag: S9, N7, N8, S10,
O5. Read that block as a unit — N7 and N8 are the bounds on S9 and belong beside
it.

**Three arms are compared**, and they are not three variants of one method:
**Kim et al.** (MPC + WBIC, the model-based baseline), **Ours** (the residual
policy, `gamma5@4M`), and **Rudin et al.** (an end-to-end RL baseline,
`unitree_rl_gym`'s Go2 recipe reproduced exactly). gamma7 and Delta remain
*variants of Ours* — a second seed and a critic ablation — and are not a fourth
and fifth arm. In this record "the baseline" without qualification means Kim et
al.; name Rudin et al. explicitly every time.

**The controller is `gamma5@4M`.** Every S-claim below reports gamma5@4M unless
it says otherwise. gamma7 is a second seed and appears only in S7 and N5; Delta
is an architecture variant and appears only in S8. Taking each direction's best
across the three would raise the lateral headline to 1.77× and the downward to
1.16×, but a per-direction maximum over models is a property of no model. An
earlier version of this ledger did that; it has been corrected.

---

## S1 — The residual improves lateral push resistance

**Claim.** Against a protocol-matched baseline measured on the same ladder,
**gamma5@4M** raises the impulse at 50% survival by **≈1.7× on both lateral
axes**: left 22.0 → 38.6 N·s (1.75×) and right 21.4 → 36.4 N·s (1.70×).

**Status: supported.** Measured twice. The shared-ladder run
(`03_results/lr_symmetry/`) places both directions and all controllers on
identical rungs and is the preferred source.

**One controller.** Both figures are gamma5@4M. An earlier version of this
claim quoted right as 1.77× — that was *gamma7's* number, and pairing it with
gamma5's left figure made the headline a per-direction maximum over two models
rather than a property of either. The cost of the correction is small (1.77 →
1.70) and the claim is now about one policy.

**Ladder-placement sensitivity, disclosed.** The right figure is stable at
1.70× across both ladders. The left figure is not: the principal ladder gives
1.55× and the shared ladder 1.75×, because the *baseline's* left J50 lands at
24.5 on one and 22.0 on the other. Both interpolate the same underlying
survival curve — the re-measurement reproduced it episode-for-episode — and
differ only in where the rungs sit relative to the crossing. Treat lateral J50
as carrying **±2 N·s from ladder placement** on top of its sampling interval
(limitation L2), and quote the improvement as **≈1.7×**, not to three
significant figures.

**Superseded figure.** An earlier version claimed **2.16×**, dividing a
nominal-init policy J50 by a randomised-init baseline J50. See
`deprecated/README.md`.

## S2 — The residual improves downward push resistance

**Claim.** Downward J50 rises from 91.5 to **102.0 N·s** (gamma5@4M),
**1.11×** — 91.50 [90.09, 92.73] against 101.96 [100.88, 103.41]. Intervals do
not overlap.

**Status: supported.** Smaller than the lateral effect but unambiguous, and it
is accompanied by a large tail effect (S3).

**One controller.** An earlier version quoted 105.7 N·s / 1.16×, which is
gamma7's. gamma7 does reach further down than gamma5 here, and that is recorded
under S7 — but it is not the headline, because the headline is one policy.

---

## S3 — The residual changes the *shape* of failure, not only its threshold

**This is the study's most important finding and the one J50 conceals.**

**Claim.** In the forward direction gamma5@4M's J50 is statistically
indistinguishable from the baseline's — 46.1 [45.6, 46.8] against 46.4
[43.5, 48.2] — yet at 64 N·s the baseline fails **all 128** episodes while the
policy survives **31 of 128** (24%), p = 1.2e-10. Across 51–64 N·s the policy
holds 22%, 19%, 24% while the baseline falls 33% → 5% → 0%.

The same pattern appears downward: at 104 N·s the baseline survives 3/128 and
gamma5@4M 50/128, p = 2.6e-14 — the largest tail effect in the study by
p-value. At 112 N·s the baseline is at 0/128 and gamma5@4M still takes 10/128,
p = 0.0016.

**Status: supported.** The baseline exhibits a hard capability boundary; the
learned controller degrades gracefully instead. A summary statistic taken at
the 50% crossing cannot see this, which is why this record reports curves.

**Consequence for the paper.** "Improves in three of six directions" is a
misleading summary of these data. The residual does two distinguishable
things: it *shifts the median* laterally and downward, and it *converts a cliff
into a graded failure* forward.

---

## S4 — Some survival curves are non-monotone; it is not a baseline-only trait

**Revised 2026-09-10 by the Delta measurement.** The earlier form of this claim
said the *baseline's* curves are non-monotone and the *policies'* are not. The
second half is false in general.

**Claim.** Testing all 36 adjacent-rung transitions per controller for a rise
in survival with increasing impulse:

| controller | rises | significant |
|---|---|---|
| WBIC | 3 | **1** — up 43 → 47 N·s, 25 → 58/128, p < 1e-4 |
| gamma5@4M | 2 | 0 |
| gamma7 | 2 | 0 |
| Delta | 1 | **1** — left 22 → 28 N·s, 101 → 124/128, p < 1e-4 |

Two of the four controllers measured on this ladder have a significant
reversal, one model-based and one learned. Learning does not remove the
phenomenon; gamma5 and gamma7 simply do not exhibit it.

Force delivery is audited exact at both rungs, and each baseline episode runs
in its own simulator process, so neither injection error nor state
accumulation explains it. The failure mode changes: median absolute peak roll
among failures runs 1.75, 1.37, **0.31**, **0.46**, 1.12 rad across
35/39/43/47/52 N·s.

**Status: supported as an observation.** The *explanation* is not — see O2,
which now has two instances to account for on two different axes.

**For the paper.** The safe sentence is "gamma5@4M's survival curves are
monotone across all 24 transitions, while the baseline's upward curve is not."
Do not generalise that to learned controllers as a class — `Delta` is the
counter-example, in this same record.

---

## S5 — The gains are not uniform across directions

**Claim.** For gamma5@4M: upward is a tie (1.02×, intervals essentially
adjacent), and forward and backward are marginal **losses** in J50 terms
(0.99× and 0.96×). The second seed is worse in both sagittal directions
(gamma7: 0.85× and 0.84×) — see S7.

**Status: supported.** Note that forward is simultaneously a loss in J50 and a
large win in the tail (S3). Both are true; they are different questions.

---

## S6 — The evaluation pipeline is bit-for-bit deterministic

**Claim.** Fifteen cells (1920 episodes) re-measured under an identical seed and
protocol reproduced the original **episode by episode** — the same per-episode
outcome vector, not merely the same totals. This covers the native serial
baseline path and the vectorised RL path alike.

**Status: supported.** It also establishes that the 6 simulator timeouts
recorded during the principal ladder perturbed no outcome.

---

## S7 — An independent seed reproduces the sign of every effect, but not its size

**Claim.** gamma7 — a different seed, schedule, step budget and selection rule
— gives the same *direction* of result as gamma5@4M in all six axes, and a
materially different *magnitude* in two.

| direction | gamma5@4M | gamma7 | sign agrees? |
|---|---|---|---|
| left | 1.55× | 1.40× | yes |
| right | 1.70× | 1.77× | yes |
| down | 1.11× | 1.16× | yes |
| up | 1.02× | 1.02× | yes (tie) |
| fwd | 0.99× | **0.85×** | yes, but 15 pts worse |
| back | 0.96× | **0.84×** | yes, but 12 pts worse |

(Ratios against WBIC on the principal ladder.)

The tail effect of S3 also replicates: gamma7 is significant forward at 57 and
64 N·s and downward at 104 and 112 N·s. It is *not* significant in the right
tail at 42 N·s (16/128 vs 10/128, p = 0.30) where gamma5@4M is (26/128,
p = 0.0064).

**Status: supported, and this is the strongest statement two seeds permit.**
Sign agreement across six independent directions is not nothing: it says the
lateral and downward gains, the upward tie and the sagittal cost are properties
of the *method* rather than of one lucky run. Magnitude is another matter — the
sagittal cost differs by more than the entire downward effect — so no
quantitative claim should rest on a single seed.

**What this does not license.** It does not license attributing the difference
to any one of the four axes on which the two runs differ (N5), and it does not
make gamma7 a fallback headline: gamma7 is the worse controller overall,
surrendering ~15% of baseline capability forward and backward.

---

## S8 — A privileged critic moves capability between axes without touching the actor

**Claim.** Delta — identical to gamma5 in dynamics, reward, commands, controller
stack and actor input, differing only in that its *critic* also receives applied
force and physical foot contacts during training — trades lateral capability for
sagittal capability.

| direction | gamma5@4M | Delta | Delta/gamma5 |
|---|---|---|---|
| fwd | 46.1 | **49.0** | 1.06 |
| back | 63.8 | **67.0** | 1.05 |
| left | **38.0** | 33.7 | 0.89 |
| right | **36.4** | 34.0 | 0.93 |
| up | 40.9 | 41.2 | 1.01 |
| down | 102.0 | **104.9** | 1.03 |

Paired McNemar over 42 cells: 19 differ significantly, 10 to Delta and 9 to
gamma5. Delta also matches or exceeds the baseline in **all six** directions,
where gamma5 concedes forward (0.99×) and backward (0.96×) — but forward,
backward and upward are interval-overlapping ties, so the defensible phrasing
is "matches or exceeds", not "improves in all six".

Delta additionally produces the largest single effect in the study: downward at
104 N·s, 70/128 against the baseline's 3/128, p = 6.0e-23.

**Status: supported as a measurement, unsupported as a causal attribution.**
Delta differs from gamma5 in seed as well as architecture — the same
confounding as N5 — so the trade is real but its *cause* is not established at
n = 1 per arm. Two Delta seeds (~80 min) would settle it.

**Not the headline.** gamma5@4M remains the reported controller. Delta belongs
in the paper as an ablation on the critic's information set, which is a
sharper contribution than a leaderboard position: it shows *where* a residual
helps is a function of what the critic saw during training, with the actor's
inputs held fixed. Full result: `03_results/delta_ladder/`.

---

## S9 — An end-to-end RL baseline does not reproduce the residual method's result

**Claim.** A standard end-to-end RL locomotion policy — `unitree_rl_gym`'s Go2
recipe reproduced exactly, `rsl_rl` v1.0.2, 147 M steps, no tuning by us — is
**not** a substitute for the residual method on this task. Measured on the
identical ladder at n = 128 (`03_results/rudin_ladder/`):

| direction | Kim et al. | Ours | Rudin et al. |
|---|---|---|---|
| left | 24.52 | **37.96** | 32.50 |
| right | 21.40 | **36.44** | 24.59 |
| back | 66.47 | 63.78 | **73.33** |
| up | 39.94 | 40.92 | **> 58** (censored) |
| fwd | 46.40 | 46.11 | **< 30** (censored) |
| down | 91.50 | **101.96** | **< 70** (censored) |

Laterally — where the paper's headline lives — Ours leads it on both axes and is
significantly better in 7 of 14 lateral cells (Fisher, Holm over 42 cells). The
baseline is markedly better backward and upward, and collapses forward and
downward, surviving no episode at any forward rung and none at 70 N·s downward
where both other arms are at 128/128.

**Status: supported as a measurement.** It is not a weak policy — mean episode
length 1001 of 1000, 0.957 of maximum linear-velocity tracking — so this is a
push-recovery result, not a failed training run.

**Two hard limits on how far this may be pushed**, both below: the arm runs a
22% weaker knee (N8), and three of its six directions have no J50 at all (N7).

## N7 — NOT SUPPORTED: any J50 ratio for the third arm forward, downward or upward

The ladder was placed to bracket Kim and Ours. The Rudin arm is below 50% at the
lowest forward and downward rung and above 50% at the highest upward rung, so
those three entries are censoring bounds (`<30`, `<70`, `>58`), not estimates.
Quote the curve in those directions. Extending the ladders costs ~15 min and
would remove this restriction (limitation L13).

## N8 — NOT SUPPORTED: attributing the third arm's sagittal collapse to end-to-end RL

That arm's recipe sets a **35.55 N·m calf torque limit against the 45.43 N·m**
the other two arms run (`quadruped_pd.h:380`, applied in that environment only). Its
two collapse directions, forward and downward, are the knee-dominated ones. The
method and the actuator limit are perfectly confounded, so "end-to-end RL
recovers poorly forward" and "this policy had 22% less knee torque" cannot be
separated from this data. See limitation L12 — a ~35 min re-run at 45.43 N·m
would settle it. Until then the defensible phrasing is *"the recipe as specified,
including its torque limits"*, not *"end-to-end RL"*.

## S10 — The survival band mismeasures a controller whose stance height sits near its edge

**Claim.** Scoring the same episodes under the height band and under legged_gym's
own fall rule disagrees **in opposite directions on different axes** for the
Rudin arm, which walks at 0.207 m — 7 mm above the 0.20 m floor:

- **left 10 N·s:** 81/128 by the band, **128/128** by the fall rule. The band
  counts a shallow dip as a fall.
- **up 58 N·s:** 79/128 by the band, **2/128** by the fall rule. The band misses
  a tip-over, because it never references attitude.

**Status: supported.** Both rules observe every episode over the full window
(that arm's environment runs with termination disabled), so this is a clean
sensitivity check, not a censoring artifact.

**Consequence for the paper.** O1 established that the band is not manufacturing
the *residual arms'* results, and that finding stands — but it was measured on
arms standing ~0.30 m and does not transfer to one standing 7 mm above the floor.
Report both rules for this arm, or its upward result is wrong by 77 episodes.
This does not affect any Kim or Ours number.

## O5 — OPEN: the third arm's forward fall-rule curve reverses

Under the fall rule, forward survival runs 4, 0, 0, 0, 0, 0, **51** of 128 across
30 → 64 N·s. Rising survival under a doubled push is not physical. Truncation is
excluded — all 128 episodes in both cells ran the full window — and the primary
z-band result is untouched (all 51 failed the band). Hypothesis, untested: a
large forward push produces a ballistic phase and a recovery where a moderate one
produces a stumble into base contact. This is a second instance of the O2 pattern
and, like O2, is not established. Do not report that column until it is.

## N1 — REFUTED: "improvement in all six directions"

Contradicted directly. Upward is a tie and forward/backward are J50 losses. Any
six-of-six framing must be removed.

---

## N2 — REFUTED: "2.16× lateral improvement"

Protocol mismatch, corrected to 1.55×. See S1 and `deprecated/README.md`.

---

## N3 — REFUTED: the threshold test

An earlier protocol scored survival at each direction's baseline J50 — i.e. at
the impulse where the baseline survives 50% *by construction*. The bar is a
coin flip by definition, so the test cannot distinguish controllers. Removed.
See `deprecated/README.md`.

---

## N4 — NOT SUPPORTED: any scalar J50 for the baseline in the upward direction

Because that curve is significantly non-monotone (S4), the interpolated
crossing at 39.9 N·s is an artefact of taking the *first* crossing. Report the
upward curve; do not quote a baseline upward J50.

---

## N5 — NOT SUPPORTED: any claim distinguishing gamma5 from gamma7

The two policies differ in seed (0 vs 21) **and** in disturbance schedule
(constant vs ramped) **and** in total steps (40 M vs 30 M) **and** in
checkpoint selection (selected vs final). Every observed difference between
them is confounded across four axes at n = 2. gamma7 leads on right and down,
gamma5@4M on left and forward; neither dominates. Nothing may be concluded
about curricula from this.

---

## N6 — NOT SUPPORTED: "gains only where the baseline has slack"

An earlier structural claim held that a residual can only add capability where
the underlying controller has slack, and that this explained the flat forward
result. **S3 refutes it.** The single largest effect in the study is at forward
64 N·s, precisely where the baseline has none — it fails every episode there.
The residual is not confined to the baseline's slack.

---

## O1 — CLOSED: does the scoring band explain the forward plateau?

**No.** Measured directly (`03_results/failure_shape/`, `terminate_when_unhealthy`
overridden to observe post-boundary behaviour, 96 episodes). Failures are
genuine falls: 45 of 55 end tipped past 40°, and the median failing episode
bottoms at ~0.11 m — roughly a third of standing height and ~0.09 m below the
band edge. Only 7 of 96 episodes (≈7%) dipped out and recovered, spread evenly
across directions. The one-strike scoring rule is not manufacturing the result.

---

## O2 — OPEN: why is the baseline's upward curve non-monotone?

Working hypothesis: sensitivity of the discrete contact schedule to the gait
phase at which contact is re-established after an upward disturbance. Heavier
upward pushes unload the feet longer, shifting re-contact phase; median failure
time differs by ~0.14 s between the two cells, close to the 0.2 s gait
half-period. **Not established.** Requires a phase-swept experiment at fixed
impulse, which has not been run.

---

## O3 — CLOSED: is lateral capability genuinely asymmetric?

**The baseline is laterally symmetric at the median; its asymmetry is confined
to the tail; and the policies' asymmetries are learned, not structural.**

Measured on a shared ladder with paired McNemar tests
(`03_results/lr_symmetry/`):

- **Baseline J50 left 22.0 vs right 21.4, ratio 1.03.** The 14% gap seen in the
  principal ladder was ladder placement, not physics.
- **The baseline's lateral curves cross.** Right is marginally better at the
  lowest rung; left is better from 24 N·s upward, significantly at 36 N·s
  (31/128 vs 14/128, McNemar p = 0.012). Consistent with the measured pre-push
  rightward drift of −0.041 m/s mattering most where margin is thinnest.
- **The two policies show opposite, significant asymmetries.** gamma5@4M is
  better to the left at four of five rungs (p down to 0.0001); gamma7 is better
  to the right at two (0/128 vs 16/128 at 42 N·s, p < 0.0001). A fixed platform
  property cannot produce opposite biases in two policies.

**Consequence.** Per-direction claims about a *single* policy carry an
unquantified idiosyncratic component that cannot be separated from seed noise
at n = 2. The baseline-versus-policy comparison is unaffected: it is measured
against the same baseline on both sides.

## O4 — OPEN: seed variance

Two seeds. Every between-policy difference is confounded with seed. See
`limitations.md`, L7.
