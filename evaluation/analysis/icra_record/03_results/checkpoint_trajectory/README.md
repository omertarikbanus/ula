# Capability across training — checkpoint trajectory

**Source:** `results/20260908_ckpttraj_p01` … `p16`, manifest
`results/20260908_ckpttraj_manifest.json`
**Design:** 32 checkpoints (20 from gamma5, 12 from gamma7), each scored on
6 directions × 2 rungs × 32 episodes = **384 episodes per checkpoint**.

## What the rungs are, and what this measurement can therefore be used for

The two rungs per direction bracket the *policy* reference J50 recorded in the
manifest (e.g. forward 40 and 54 N·s against a 47.0 reference). Every
checkpoint is scored at the same rungs.

**This makes it a valid relative comparison between checkpoints and an invalid
absolute measure.** The pooled percentage below is a score on a fixed
difficulty ladder, not a survival rate at any physically meaningful operating
point. Do not report the absolute number; report the shape.

## Result

Pooled survival across all 384 episodes per checkpoint.

| gamma5 | M steps | pooled | | gamma7 | block | pooled |
|---|---|---|---|---|---|---|
| g5s1_02M | 2 | 38.5% | | g7_b01 | 1 | 37.2% |
| g5s1_04M | 4 | 38.3% | | g7_b02 | 2 | 34.9% |
| g5s1_06M | 6 | 40.4% | | g7_b03 | 3 | 34.1% |
| g5s1_08M | 8 | 39.3% | | g7_b04 | 4 | 33.6% |
| g5s1_10M | 10 | 38.8% | | g7_b05 | 5 | 35.4% |
| g5s1_12M | 12 | 38.0% | | g7_b06 | 6 | 35.9% |
| g5s1_14M | 14 | 40.6% | | g7_b07 | 7 | 38.8% |
| g5s1_16M | 16 | 41.9% | | g7_b08 | 8 | 37.8% |
| g5s1_18M | 18 | 39.8% | | g7_b09 | 9 | 38.8% |
| g5s1_20M | 20 | 41.4% | | g7_b10 | 10 | 40.9% |
| g5s2_02M | 22 | 43.5% | | g7_b11 | 11 | 41.1% |
| g5s2_04M | 24 | 41.1% | | g7_b12 | 12 | **43.8%** |
| g5s2_06M | 26 | 44.3% | | | | |
| g5s2_08M | 28 | 46.4% | | | | |
| g5s2_10M | 30 | 45.6% | | | | |
| g5s3_02M | 32 | **47.7%** | | | | |
| **g5s3_04M** | **34** | **47.7%** ← evaluated | | | | |
| g5s3_06M | 36 | **47.7%** | | | | |
| g5s3_08M | 38 | 47.1% | | | | |
| g5s3_10M | 40 | 45.6% | | | | |

Machine-readable: `../../data/checkpoint_trajectory.csv`.

## Findings

**gamma5 improves through training and then plateaus.** 38.5% at 2 M rising to
a flat 47.7% across 32–36 M, then easing to 45.6% at 40 M. Stage 1 (20 M at
lr 1e-5) is nearly flat, 38–42%; almost all of the gain arrives in stages 2 and
3 at lr 1e-6. **The low-learning-rate stages, not the long high-rate stage, are
where this recipe earns its capability.**

**gamma7 was still improving when training stopped.** It rises monotonically
from block 3 onward and its best checkpoint is its last, 43.8%. It has not
converged, so its comparison against gamma5 is a comparison against an
unconverged model. This strengthens limitation L7 and claim N5: gamma7 is
not "the curriculum result", it is "the curriculum result, stopped early".

**gamma7 gets worse before it gets better.** 37.2% → 33.6% over blocks 1–4,
which are exactly the blocks where the disturbance ceiling is ramping
(40 → 78 N). Consistent with the ramp making the task harder faster than the
policy adapts; not established, since n = 384 per point gives roughly
±5 percentage points.

## Bearing on checkpoint-selection bias (limitation L3)

The evaluated gamma5 checkpoint, `g5s3_04M`, is **tied at 47.7% with the
checkpoints 2 M before and after it** — 183/384 in all three cases. The
selection did not pick a lucky spike out of a noisy sequence; it picked one of
three equal members of a flat plateau. That materially weakens the
selection-bias concern, though it also means nothing distinguishes this
checkpoint from its neighbours.

## Recorded defect in the manifest

The manifest assigns gamma7 blocks a uniform 2 M steps each, giving block 12 a
label of 24 M. That is wrong: blocks 11 and 12 are 5 M steps each
(`01_training/runs.md`), so the true cumulative totals are 25 M and 30 M. The
`msteps` field is unreliable for gamma7 and correct for gamma5. Ordering is
unaffected.
