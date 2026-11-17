# ARCHIVED — superseded by the training-time ablation study

**This document is archived.** Every number below comes from masking an
action channel at the policy's output *after* training a single unablated
network with that channel present (Section 7, Limitation #2, of this very
document flags the defect: it measures "what does this channel contribute to
the trained controller", a distribution-shift question, not "what would
training without this channel produce"). It is not a complete ablation study
in the sense a paper normally means the term, and per the user's direction on
2026-09-16 it is withdrawn from the active result set for that reason.

**The result of record is now `docs/ABLATION_RESULTS.md`**, which retrains one
policy per channel from scratch with the channel forced neutral on every
training step, not just at evaluation. Where the two methods can be compared
directly, the new document's Section 5 does so.

This file is kept for provenance and for the reproduction commands, plot
scripts, and per-direction v50 analysis it contains, none of which are
reproduced in the new document. Figures live in
`evaluations/analysis/_archive/20260915_ablation/` (also archived).

---

# Channel-ablation results — Epsilon, three seeds

**Status: RESULT OF RECORD.** Collected 2026-09-15 on the workstation.
Supersedes the 2026-09-15 laptop campaign entirely; see *Withdrawn* at the end.

Which of the five learned command channels actually carries push recovery, and
how much. Every number below comes from one collection, one mode, one ladder.

---

## 1. What was collected

| | |
|---|---|
| arms | unablated `full` + 5 single-channel ablations |
| grid | 6 directions x 10 rungs (0.5-5.0 m/s, 0.5 steps) = 60 cells |
| episodes | **64 per cell per seed; 192 pooled** |
| training seeds | 0, 1, 2 (`quadruped_ppo_model.zip`, the proposed arm) |
| total | 1,080 cells, **69,120 episodes**, every arm exited `rc=0` |
| protocol | velocity, `add`, `body_latched_at_onset`, `--randomize-init` |
| force-RNG seeds | base 120 (disjoint from the paper ladder's 100-115) |
| mode | `--survival-only`, vectorised, **one mode for every arm** |
| simulator | `431313637a168865...` (kPRelMax 0.30), preflight-gated |
| wall clock | 2 h 51 m, 18 concurrent processes |
| driver | `evaluations/workstation/campaign.sh grid` |

Checkpoints: seed 0 `fdc9cbee4cd5f329...`, seed 1 `606bb391e49596ac...`,
seed 2 `3b3d6ff5a2282356...`.

### The reference arm reproduces the paper

The `full` arm here is an independent re-measurement of the proposed
controller: different force seeds (120-179 vs 100-115), different sample size
(64 vs 100 per cell).

| seed | this grid | `EPSILON_PROPOSED_MODEL.md` | diff |
|---|---|---|---|
| 0 | 77.63 | 77.43 | +0.20 |
| 1 | 76.12 | 76.08 | +0.04 |
| 2 | 78.49 | 78.37 | +0.12 |
| **mean** | **77.41 +/- 1.20** | **77.29 +/- 1.15** | **+0.12** |

Every seed reproduces within 0.2 points in the same rank order. This is the
strongest evidence we have that the evaluation protocol is stable, and it is
worth citing in the paper independently of the ablation.

---

## 2. Channel importance

Grid survival is the mean over all 60 cells. `seed sd` is the standard
deviation of the three per-seed scores.

| channel removed | s0 | s1 | s2 | pooled | delta | seed sd |
|---|---|---|---|---|---|---|
| — (unablated) | 77.63 | 76.12 | 78.49 | **77.41** | — | 1.20 |
| stance force (`no_grf`) | 76.90 | 75.55 | 78.78 | 77.07 | **-0.34** | 1.62 |
| body height (`no_height`) | 77.42 | 75.39 | 77.66 | 76.82 | **-0.59** | 1.25 |
| body velocity (`no_velocity`) | 73.54 | 73.23 | 75.73 | 74.17 | **-3.25** | 1.36 |
| gait rate (`no_gait`) | 66.98 | 68.28 | 68.52 | 67.93 | **-9.49** | 0.83 |
| foothold (`no_footsteps`) | 64.19 | 65.05 | 64.87 | 64.70 | **-12.71** | 0.45 |

Two channels are **recovery-silent**: stance force and body height cost less
than 0.6 points, inside the seed spread. At 192 episodes per cell this is a
measured null, not the censored non-result the laptop grid produced.

Silent in recovery is not the same as useless. In the nominal-cost experiment
(`analysis/expB_nominal_comparison.csv`) removing the stance-force channel
costs **+13.1% mechanical CoT** and **+15.0% power**, so it earns its place on
efficiency. The height residual is flat there too (+0.8% CoT) and currently has
**no demonstrated function in either regime**.

---

## 3. 50% survival thresholds (v50)

Linear interpolation between the rungs straddling 50%. `>5.0` is
right-censored: the curve never reaches 50% inside the ladder and is reported
as a bound, never as the ceiling value.

| direction | unablated | foothold | gait rate | body vel. | stance force | body height |
|---|---|---|---|---|---|---|
| forward | 4.49 | **3.36** | 3.76 | 4.19 | 4.41 | 4.48 |
| backward | >5.0 | 5.00 | 4.46 | >5.0 | >5.0 | >5.0 |
| left | 4.23 | **2.49** | 3.80 | 3.86 | 4.13 | 4.13 |
| right | 3.77 | **2.65** | 3.56 | 3.69 | 3.75 | 3.79 |
| up | 3.42 | 2.80 | **2.53** | 3.39 | 3.38 | 3.32 |
| down | 3.66 | **4.81** | 3.63 | 3.61 | 3.82 | 3.67 |

32 of 36 (direction, arm) pairs have a measurable v50. The laptop grid, which
stopped at 3.0 m/s, resolved **9 of 36** — that is the single reason this
collection exists.

### Delta v50, with per-seed sign agreement

`OK` means all three seeds moved the same way; `MIX` means the seeds disagree
in sign, i.e. the effect is indistinguishable from noise.

| direction | channel | delta | % | s0 | s1 | s2 | |
|---|---|---|---|---|---|---|---|
| left | foothold | **-1.74** | -41.2 | -1.89 | -1.58 | -1.72 | OK |
| **down** | **foothold** | **+1.14** | **+31.2** | **+1.34** | **+1.12** | **+1.00** | **OK** |
| right | foothold | -1.13 | -29.8 | -1.21 | -0.98 | -1.23 | OK |
| forward | foothold | -1.12 | -25.1 | -1.29 | -0.99 | -1.11 | OK |
| up | gait rate | -0.89 | -25.9 | -0.93 | -0.84 | -0.88 | OK |
| forward | gait rate | -0.73 | -16.2 | -0.88 | -0.98 | -0.44 | OK |
| up | foothold | -0.62 | -18.2 | -0.58 | -0.66 | -0.62 | OK |
| left | gait rate | -0.43 | -10.1 | -0.41 | -0.28 | -0.54 | OK |
| left | body velocity | -0.38 | -8.9 | -0.51 | -0.27 | -0.30 | OK |
| forward | body velocity | -0.29 | -6.6 | -0.56 | -0.20 | -0.14 | OK |
| down | stance force | +0.16 | +4.3 | +0.10 | +0.17 | +0.19 | OK |
| up | body height | -0.10 | -2.9 | -0.08 | -0.15 | -0.07 | OK |

Everything not listed is below 0.1 m/s or `MIX`. Every `no_grf` and `no_height`
entry except `down`/stance-force and `up`/body-height falls in that residue.

---

## 4. The foothold residual is signed, not scalar

**Removing the foothold residual improves downward-push recovery by
+1.14 m/s (+31%).**

```
down   unablated     v50 3.66   95% CI [3.60, 3.71]   100% uncensored
down   no_footsteps  v50 4.81   95% CI [4.75, 4.87]   100% uncensored
```

The intervals do not overlap, the effect replicates on all three seeds
(+1.34 / +1.12 / +1.00), and at 3.5 m/s the unablated arm sits at 65% survival
against the ablated arm's 99%.

This matters beyond the ablation table. `down` is the one direction where
Epsilon has always trailed its v9 predecessor — cliff 3.66 against v9's 4.19 —
a gap that survived every checkpoint of the ramp and was logged as unexplained
in `EPSILON_RESUME_PROMPT.md`. **This is the explanation.** The learned
foothold prior is miscalibrated for downward kicks and actively fights
recovery there, while supplying the largest single contribution to recovery in
every other direction.

The channel is therefore the controller's biggest asset *and* the sole cause of
its one known deficit. A direction-gated or sign-aware foothold residual is the
obvious follow-up; it is not attempted here.

**Do not average this channel over directions.** The `down` gain offsets the
lateral losses, and a direction-averaged foothold curve reads as a mild
regression instead of the largest and most interesting effect in the study.

---

## 5. Where each channel starts to matter

Lowest rung at which an arm falls 10+ points below the unablated arm. `--`
means it never does, anywhere on the ladder.

| channel | fwd | back | left | right | up | down |
|---|---|---|---|---|---|---|
| foothold | 3.0 | 3.5 | **2.0** | **2.0** | 3.0 | -- |
| gait rate | 2.5 | 4.0 | 3.5 | 3.5 | **2.5** | -- |
| body velocity | 3.0 | 5.0 | 3.5 | 3.5 | -- | 4.0 |
| body height | -- | -- | -- | -- | 3.5 | -- |
| stance force | -- | -- | -- | -- | -- | -- |

Stance force never separates by 10 points in any cell of the grid.

---

## 6. Reproduction

```bash
cd quadcontrol/evaluations
bash workstation/preflight.sh                      # must PASS; gates the simulator hash
RUNS=64 MAXPAR=6 bash workstation/campaign.sh grid  # ~2h51m, 18 processes
python3 expA_v50.py --ablated 'results/ws_grid_s*_*' \
    --out analysis/ws_grid_pooled_v50.csv
python3 analysis/_archive/20260915_ablation/make_figures.py
```

`expA_v50.py` pools seeds by resolving `ws_grid_s{0,1,2}_no_gait` to the single
arm `no_gait`, so their episodes accumulate into one cell before the curve is
fitted. Per-seed tables come from globbing one seed at a time.

Artifacts: `analysis/ws_grid_pooled_v50.csv`, `analysis/ws_grid_s0_v50.csv`,
`analysis/_archive/20260915_ablation/` (figures, `FIGURES.md`, `ablation_data.json`,
`analysis_log.txt`). Raw episodes are under `evaluations/results/ws_grid_s*_*/`
and are **gitignored — they exist only on this machine.**

---

## 7. Limitations

1. **Single-channel ablations only.** No interaction terms. The foothold and
   gait channels could compensate for each other; this design cannot see it.
2. **Action-level, not retraining.** A channel is neutralised at the policy
   output of a network trained with it present. It answers "what does this
   channel contribute to the trained controller", not "what would training
   without it produce".
3. **`zero_grf` is a commanded midpoint, not an absence.** Action 0 maps
   Fx/Fy to 0 N and Fz to 125 N per leg against a static share of ~73.7 N.
   The GRF channel replaces the stance force rather than adding a residual, so
   no model-based neutral exists in this path (user decision, 2026-09-14).
4. **`back` is censored for four arms.** The ladder ends at 5.0 m/s and those
   curves never reach 50%. Their entries are bounds.
5. **Nominal-cost figures come from a different collection** — seed 0 only,
   n=30, on `ckpt_85016320`, without confidence intervals, and its raw
   episodes are no longer on any machine.

---

## Withdrawn

The previous version of this document reported v50 losses of -39% / -28% in
left / right for `no_footsteps`, -24% in `up` for `no_gait`, and "three
channels are recovery-silent". Those numbers came from a grid that stopped at
3.0 m/s, leaving **27 of 36 pairs censored**, and that collected its ablated
arms with full traces while its reference was vectorised — a mode mix measured
to shift survival 3-7 points. Both defects are corrected here.

The directional conclusions survived; the magnitudes did not, and the count of
silent channels dropped from three to two. The withdrawn claim that the body
velocity residual is recovery-silent is **wrong**: it costs 3.25 points and
separates by 10+ points in four directions.
