# Superseded results — retained with the reason each was withdrawn

Nothing here should be used. It is kept so that a reader who encounters these
numbers elsewhere in the repository knows they were withdrawn, and why.

---

## D1 — The "2.16× lateral improvement"

**Withdrawn.** Computed as 37.7 / 17.43 — a **nominal-init** policy J50 divided
by a **randomised-init** baseline J50. Matched-protocol measurement gives
24.5 → 38.0, i.e. **1.55×**.

Where it appears: earlier drafts of this record's claim ledger, and any
document quoting a lateral improvement above 2×.

Correct figures: claim S1.

---

## D2 — The threshold test

**Withdrawn as structurally invalid.** The protocol scored survival at each
direction's *baseline* J50 — the impulse at which the baseline survives 50% by
construction. The bar was therefore a coin flip by definition, and the test
could not distinguish controllers no matter how many episodes it ran.

Replaced by the impulse ladder, which locates each controller's own failure
point.

---

## D3 — `FORCE_SWEEP_6DIR.md`, the WBIC column

**Withdrawn.** Measured under a protocol that does not match the RL columns in
the same table. Superseded by `03_results/j50_ladder/`.

---

## D4 — `PUSH_TRAINING_COMPARISON.md`, the "gamma7 forward collapse" claim

**Withdrawn as unproven at the time it was made.** It was asserted from
32-episode cells, where the interval is ±16 points.

Note: the 128-episode measurement *does* show gamma7 weaker forward — J50 39.4
against the baseline's 46.4, ratio 0.85 — so the claim turned out to point the
right way. It was still not supported by the evidence offered for it, and the
current figure should be cited from `03_results/j50_ladder/`, not from the
original document.

---

## D5 — All 32-episode cell measurements

**Superseded**, not necessarily wrong. At n = 32 a survival estimate near 50%
carries a 95% interval of about ±16 percentage points, which cannot support a
ratio claim.

Conclusions that **changed** between the 32-episode and 128-episode
measurements:

| conclusion at n = 32 | conclusion at n = 128 |
|---|---|
| forward and backward are ties | both are marginal **losses** in J50 |
| upward inconclusive | upward is a clear tie (1.02×) |
| lateral 2.16× / 1.77× | lateral 1.55× / 1.77× |
| no tail effect identified | **large tail effects**, the study's main finding (S3) |
| baseline curves assumed monotone | one significant reversal (S4) |

The 32-episode data remain valid for what they were used for: placing the
ladder rungs.

---

## D6 — "Gains only where the baseline has slack"

**Withdrawn.** A structural argument that a residual can only add capability
where the underlying controller has margin. Refuted by the forward tail result:
at 64 N·s the baseline fails all 128 episodes — no slack whatever — and the
policy survives 31 of them. See claim N6.
