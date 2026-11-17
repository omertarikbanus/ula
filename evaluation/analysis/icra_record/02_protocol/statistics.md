# Statistical treatment

## Sample size and why it is 128

At n = 32 a survival estimate near 50% carries a 95% interval of roughly
±16 percentage points. At n = 128 it is roughly ±8. The principal ladder uses
**128 episodes per cell** for exactly this reason: a J50 confidence interval
computed from 32-episode rungs is too wide to support a ratio claim.

The record contains earlier 32-episode measurements. They are superseded and
are retained only in `deprecated/`. **Several conclusions changed between 32
and 128 episodes** — see `04_findings/claims.md`. Do not mix them.

## Interval estimates

**Wilson score intervals** for single proportions. Chosen over the normal
approximation because several cells sit at 0/128 or 128/128, where the normal
interval is degenerate.

**Bootstrap for J50.** J50 is a nonlinear function of seven correlated cell
estimates, so its interval is obtained by resampling: for each of 4000
replicates, redraw every cell as `Binomial(n, p_hat)/n`, re-interpolate the
first downward 50% crossing, and take the 2.5th and 97.5th percentiles.
Replicates in which no crossing exists are discarded. Implementation is
recorded with the results; seed 7.

**These bootstrap intervals do not propagate the ladder-placement choice.**
They express sampling error at fixed rungs. They do not express the
uncertainty from having chosen those rungs, which for a coarse ladder can
exceed it. Stated as limitation L2.

## Hypothesis tests

**Fisher's exact test** for the marginal comparison of two cells
(`scipy.stats.fisher_exact`, scipy 1.11.4). Used for controller-vs-controller
at a fixed impulse. Exact rather than chi-squared because several cells have
expected counts below 5.

**McNemar's test** for paired comparisons — available here, and only here,
because every cell shares an identical onset schedule, so episode *i* of one
cell and episode *i* of another share the same initial-condition/disturbance
scenario and gait phase (`push_injection.md`). Their realized pre-push states
remain controller-dependent. This applies to left-versus-right at a
shared impulse, which is the design of `03_results/lr_symmetry/`. It is
substantially more sensitive than Fisher at this n because it conditions on
the discordant pairs.

**Monotonicity check.** For each controller and direction, every adjacent pair
of rungs is tested for a *rise* in survival with increasing impulse. Under a
correct measurement no such rise should be significant. Results in
`04_findings/claims.md`, N4.

## Multiplicity — stated plainly

The principal ladder contains 42 force cells × 3 controllers. The tail
analysis performs 10 Fisher tests; the monotonicity analysis performs 108
(36 adjacent-rung transitions per controller for the three-controller ladder).
**No multiplicity correction is applied anywhere in this record.**

This is defensible for the large effects (`p < 1e-9` survives any correction
that could reasonably be applied) and **not** defensible for the marginal ones.
Specifically, `right 42 N·s` at `p = 0.0064` would not survive a Bonferroni
correction across 10 tail tests (threshold 0.005). Any p-value between 0.001
and 0.05 in this record should be treated as suggestive only. A paper should
either apply a correction or report these as exploratory.

## Reported quantities

For each cell: survivor count, episode count, survival rate, Wilson interval.
For each direction and controller: the full survival curve, J50 with bootstrap
interval, and the ratio to baseline J50.

**The curve is the primary result and J50 is a summary of it.** Where the two
disagree — as they do in the forward direction — the curve is correct. See
`survival_definition.md`.
