# Failure shape: are non-survivals falls, or artefacts of the scoring band?

## Why this was measured

Survival is defined as `z ∈ [0.20, 0.75]` sustained for 5.5 s after push onset.
That definition cannot, on its own, distinguish a robot that collapses from one
that dips a few centimetres below 0.20 m and walks on. If failures were mostly
the second kind, then the directions that never improved during training would
not be at a physical limit at all — they would be at the scoring band's edge,
and no reward term ever asked the policy to move it.

This matters most forward, where 40M training steps produced no measurable J50
change.

## Method

Policy: gamma5_stage3 @ 4M steps. 24 episodes per cell, full traces retained,
at the impulse where this policy sits near 50% survival in each direction.

Episodes were run with `--run-past-unhealthy`, which keeps the environment
stepping after z leaves the band instead of ending the episode there. Without
it the trace stops exactly at the moment under investigation. Survival scoring
is unaffected by the flag: it reads the z band, not the done flag.

Each trace was classified as:

- **survived** — never left the band
- **recovered** — left the band, returned, and held inside it ≥ 1.0 s
- **falling** — left the band and did not recover

`tipped` counts falling episodes whose final body tilt exceeded 0.70 rad (40°).

## Result

| cell | survived | recovered | falling | of which tipped | median dip below band | median lowest z |
|---|---|---|---|---|---|---|
| fwd 47 N·s | 8 | 3 | 13 | 10 | 0.084 m | 0.116 m |
| back 62 N·s | 11 | 0 | 13 | 11 | 0.079 m | 0.121 m |
| left 38 N·s | 7 | 2 | 15 | 12 | 0.104 m | 0.096 m |
| right 40 N·s | 8 | 2 | 14 | 12 | 0.089 m | 0.111 m |

## Interpretation

**Failures are genuine falls.** Across all four directions, 45 of 55 non-
recovering failures end with the body tilted past 40°, and the median failing
episode reaches a lowest height of about 0.11 m — roughly a third of nominal
standing height, and 0.09 m below the band edge rather than grazing it. These
are collapses, not bookkeeping.

**The scoring band costs about 7% of episodes, evenly.** Seven episodes out of
96 dipped out of the band and recovered — 3 forward, 2 left, 2 right, 0 back.
A more permissive definition would reclassify those as survivals. Forward is
marginally the most affected but not distinctively so, and the effect is far too
small and too uniform to explain why forward alone failed to improve during
training.

**Consequence for the study.** Open question O1 is closed with a negative
answer. The forward plateau is not an artefact of the survival definition, which
removes a confound and leaves the structural explanation standing: a residual
policy can only add capability where the underlying controller has slack, and
forward is where WBIC has least.

Raw per-episode classifications: `episode_classification.json`.
Source run: `results/20260908_failure_shape/`.
