> Commands in this document use the pre-monorepo layout (envpool/quadcontrol repos); see the root README.md for the current workflow.

# Channel-ablation results — training-time ablation

**Status: COMPLETE.** All 5 channels finished 2026-09-16T22:43+03:00
(`no_velocity`, `no_footsteps`, `no_height`, `no_gait`, `no_grf`), one seed
(seed 0) each, trained from scratch, evaluated at n=100 on the full grid.

Which of the five learned command channels the proposed controller actually
needs, measured by retraining a policy **with each channel forced neutral for
the entire training run**, not by masking a channel on an already-trained
network at evaluation time. The latter method — used throughout
`docs/controller/docs/_archive/CHANNEL_MASKING_STUDY_SUPERSEDED.md` — is now superseded; see
Section 9 for why, and for a direct, paired comparison of the two methods on
all five channels.

---

## 1. What was collected

| | |
|---|---|
| controller | proposed RL+WBC arm (`ours`), one checkpoint per ablated channel |
| training | from scratch, 85,000,000 steps, 256 envs, seed 0, `envpool_train_ramp123.toml` unchanged (disturbance curriculum ramps 1.0→2.0→3.0 m/s at 8.1M/24.3M steps) |
| ablation mechanism | the channel's action-group output is forced to its neutral value on **every training step** (`--action-ablation`, `ActionAblationWrapper`), so the network never receives gradient signal through that group |
| evaluation | same neutral-forcing applied at inference (`--action-ablation` in the eval harness), velocity kicks, `add` semantics, `body_latched_at_onset`, force-RNG seed 42, `--randomize-init`, `--survival-only`, n=100 episodes/cell |
| grid | 6 directions × 0.5-5.0 m/s in 0.5 steps (60 cells) for the pooled SCORE, extended per-direction beyond 5.0 by an adaptive climb until survival reaches 0 or a 10.0 m/s ceiling, for v50 |
| simulator | `431313637a168865c3577692a8aeb365d744dfa7a8d3c734910df403a2e3a71f`, pinned across every channel |
| reference arm | `epsilon_s0` (unablated), same grid, evaluated separately at `20260914_epsilon_s0_n100` — its 0.5-5.0 m/s cells are **not re-run here**; its `back` direction was extended in place to 7.5 m/s (Section 5) to resolve a v50 censoring, on the same seed (100) and protocol as its existing cells |

Full per-episode data: `evaluations/results/20260916_ablation_train_<channel>_s0_n100/`.

---

## 2. The channel interface — what each group actually commands

From `MdlRLCommandSource::applyCommand_()` and `RLConstants` (`kActionDim = 25`
for the `QuadrupedWBC-v0/v1` action space this controller uses). Leg order
`k = 0..3` is FR, FL, RR, RL. This is the ground truth every neutral value
below is checked against.

| action indices | channel (this doc's name) | mapping | limit | neutral value |
|---|---|---|---|---|
| 0, 1 | body velocity residual vx, vy (`no_velocity`) | linear | ±0.5 m/s | 0 |
| 2 | yaw-rate residual (`no_velocity`) | linear | ±0.3 rad/s | 0 |
| 3+3k, 4+3k | stance GRF Fx, Fy, leg k (`no_grf`) | linear | ±50 N | 0 |
| 5+3k | stance GRF Fz, leg k (`no_grf`) | linear to [0, 250] N | 250 N | **none exists** — action 0 commands 125 N/leg, not 0 N |
| 15+2k, 16+2k | footstep residual x, y, leg k (`no_footsteps`) | ×0.5, clamped to 0.30 m | 0.30 m | 0 |
| 23 | body-height residual (`no_height`) | linear | ±0.05 m | 0 |
| 24 | gait phase delta (`no_gait`) | linear to [0, `kMaxPhaseDelta`] | 2× the default phase delta | 0 → the planner's own default phase delta |

Four of five channels have a genuine zero-command neutral (velocity, yaw,
footstep, height, gait). **`no_grf`'s neutral is a commanded midpoint, not an
absence** — the GRF action REPLACES the stance force rather than adding a
residual to a model-based solution, so there is no "channel absent" state to
train toward; the policy always commands *some* force, and the ablation holds
it at the passive 125 N/leg split rather than at 0 N. Read every `no_grf`
number in this document as "cost of losing force *modulation* around a fixed
overpush", not "cost of losing the channel outright".

---

## 3. Why training-time, not eval-time-only

Masking a channel at the policy's output, on a network trained with that
channel present, measures "what does this channel contribute to the trained
controller" — a **distribution-shift** question, since the policy sees an
action distribution at eval time (one group suddenly pinned) that it never
saw during training, on top of whatever the channel's removal costs on its
own merits. It does not measure "what would training without this channel
produce", which is what a paper ablation is normally understood to ask.

This study closes that gap: each channel is forced to its neutral value from
the first training step, so the policy adapts its use of the remaining
channels around the missing one, exactly as it would if the channel had never
existed in the action space.

---

## 4. Channel importance

`SCORE` is survived episodes over 6,000 (60 cells × 100 episodes), on the
frozen 0.5-5.0 m/s grid — the same scoring convention as the archived
eval-time-only study, so the two are directly comparable in Section 9.

| channel | fwd | back | left | right | up | down | noforce | **SCORE** |
|---|---|---|---|---|---|---|---|---|
| unablated (`epsilon_s0`) | 81.1% | 95.0% | 81.9% | 74.4% | 65.0% | 67.2% | 100% | **77.43** |
| `no_velocity` | 82.2% | 94.7% | 71.4% | 73.3% | 65.5% | 63.3% | 100% | **75.07** |
| `no_footsteps` | 67.1% | 92.4% | 57.1% | 53.5% | 56.1% | 73.4% | 100% | **66.60** |
| `no_height` | 85.4% | 93.7% | 83.6% | 74.3% | 59.1% | 65.1% | 100% | **76.87** |
| `no_gait` | 87.6% | 91.9% | 80.5% | 81.1% | 52.0% | 64.8% | 100% | **76.32** |
| `no_grf` | 86.9% | 96.9% | 77.9% | 72.2% | 60.5% | 61.2% | 100% | **75.93** |

Final ranking by SCORE delta (worst first): `no_footsteps` (-10.83),
`no_velocity` (-2.36), `no_grf` (-1.50), `no_gait` (-1.11), `no_height`
(-0.56). `no_footsteps` is the overwhelming largest cost — nearly 5× the next
largest. Everything else is within, or close to, the archived 3-seed study's
seed-sd band (0.45-1.62 points across its five channels) **when read as a
pooled number** — but see Section 7: **`no_height`, `no_gait`, and
`no_velocity` all have non-uniform, partly-canceling per-direction patterns**,
and pooling across direction hides the more interesting result for three of
the five channels.

---

## 5. Full per-rung survival curves

Every cell this study collected, 0.5 m/s to wherever survival reaches 0.
Unlike the archived eval-time-only study — which stopped at 5.0 m/s and left
27 of 36 (direction, arm) pairs **censored** — every v50 in Section 6 is now
uncensored, for every channel and every direction. The unablated reference's
`back` curve was originally evaluated separately (Section 1) only out to
5.0 m/s (60% survival, `>5.0` censored); it was extended here with five more
rungs on its own identity-matched protocol (seed 100, `add`, `body_latched_at_onset`,
same checkpoint) to 5.5:26%, 6.0:18%, 6.5:9%, 7.0:1%, 7.5:0%, resolving the
censoring.

```
unablated
  fwd    0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:83  4:59  4.5:48  5:21
  back   0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:100 4:99  4.5:91  5:60  5.5:26  6:18  6.5:9  7:1  7.5:0
  left   0.5:100  1:100  1.5:100  2:100  2.5:100  3:98   3.5:96  4:71  4.5:29  5:25
  right  0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:74  4:40  4.5:18  5:12
  up     0.5:100  1:100  1.5:100  2:100  2.5:99   3:89   3.5:40  4:15  4.5:4   5:3
  down   0.5:100  1:100  1.5:100  2:100  2.5:100  3:99   3.5:61  4:12  4.5:0   5:0

no_velocity
  fwd    0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:91  4:65  4.5:41  5:25  5.5:15  6:6  6.5:8  7:5  7.5:3  8:1  8.5:1  9:0
  back   0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:99  4:96  4.5:86  5:66  5.5:36  6:14  6.5:9  7:2  7.5:0
  left   0.5:100  1:100  1.5:100  2:100  2.5:100  3:87   3.5:67  4:35  4.5:20  5:5   5.5:2   6:1
  right  0.5:100  1:100  1.5:100  2:99   2.5:96   3:96   3.5:66  4:41  4.5:19  5:16  5.5:7   6:6  6.5:5  7:1  7.5:0
  up     0.5:100  1:100  1.5:100  2:100  2.5:100  3:89   3.5:49  4:13  4.5:3   5:1   5.5:0
  down   0.5:100  1:100  1.5:100  2:100  2.5:100  3:85   3.5:46  4:2   4.5:0   5:0

no_footsteps
  fwd    0.5:100  1:100  1.5:100  2:98   2.5:100  3:88   3.5:54  4:20  4.5:8   5:3   5.5:1   6:0
  back   0.5:100  1:100  1.5:100  2:100  2.5:100  3:92   3.5:91  4:87  4.5:88  5:66  5.5:36  6:24  6.5:5  7:4  7.5:0
  left   0.5:100  1:100  1.5:100  2:99   2.5:77   3:52   3.5:35  4:7   4.5:1   5:0
  right  0.5:100  1:100  1.5:100  2:93   2.5:77   3:45   3.5:13  4:6   4.5:1   5:0
  up     0.5:100  1:100  1.5:100  2:100  2.5:98   3:51   3.5:10  4:2   4.5:0   5:0
  down   0.5:100  1:100  1.5:100  2:100  2.5:100  3:94   3.5:88  4:43  4.5:9   5:0

no_height
  fwd    0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:88  4:78  4.5:66  5:22  5.5:10  6:3  6.5:2  7:3  7.5:1  8:1  8.5:1  9:1  9.5:0
  back   0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:100 4:98  4.5:82  5:57  5.5:38  6:16  6.5:9  7:5  7.5:1  8:0
  left   0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:99  4:75  4.5:46  5:16  5.5:5   6:2   6.5:0
  right  0.5:100  1:100  1.5:100  2:100  2.5:100  3:86   3.5:75  4:50  4.5:23  5:9   5.5:8   6:3  6.5:2  7:0
  up     0.5:100  1:100  1.5:100  2:100  2.5:97   3:64   3.5:13  4:13  4.5:3   5:1   5.5:1   6:2  6.5:1  7:1  7.5:0
  down   0.5:100  1:100  1.5:100  2:100  2.5:100  3:88   3.5:48  4:15  4.5:0   5:0

no_gait
  fwd    0.5:100  1:100  1.5:100  2:100  2.5:100  3:99  3.5:100  4:87  4.5:61  5:29  5.5:12  6:4  6.5:2  7:0
  back   0.5:100  1:100  1.5:100  2:100  2.5:100  3:100 3.5:100  4:97  4.5:81  5:41  5.5:19  6:5  6.5:2  7:0
  left   0.5:100  1:100  1.5:100  2:100  2.5:100  3:99  3.5:100  4:78  4.5:16  5:12  5.5:4   6:1  6.5:0
  right  0.5:100  1:100  1.5:100  2:100  2.5:100  3:100 3.5:96   4:73  4.5:37  5:5   5.5:4   6:4  6.5:2  7:0
  up     0.5:100  1:100  1.5:100  2:100  2.5:89   3:20  3.5:4    4:5   4.5:1   5:1   5.5:2   6:0
  down   0.5:100  1:100  1.5:100  2:100  2.5:100  3:90  3.5:51   4:7   4.5:0   5:0

no_grf
  fwd    0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:97  4:88  4.5:61  5:23  5.5:7   6:1  6.5:5  7:3  7.5:0
  back   0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:99  4:98  4.5:94  5:78  5.5:53  6:23 6.5:5  7:5  7.5:0
  left   0.5:100  1:100  1.5:100  2:100  2.5:100  3:100  3.5:93  4:55  4.5:22  5:9   5.5:8   6:5  6.5:3  7:2  7.5:0
  right  0.5:100  1:100  1.5:100  2:100  2.5:97   3:86   3.5:68  4:53  4.5:17  5:1   5.5:0
  up     0.5:100  1:100  1.5:99   2:99   2.5:98   3:76   3.5:26  4:6   4.5:0   5:1   5.5:0
  down   0.5:100  1:100  1.5:100  2:100  2.5:100  3:74   3.5:34  4:4   4.5:0   5:0
```

---

## 6. 50% survival thresholds (v50)

Linear interpolation between the rungs straddling 50%, computed from the full
curves in Section 5 (which extend past 5.0 m/s where the base+extension grid
alone would leave a cell censored).

| direction | unablated | no_velocity | no_footsteps | no_height | no_gait | no_grf |
|---|---|---|---|---|---|---|
| fwd | 4.41 | 4.31 | 3.56 | 4.68 | 4.67 | 4.64 |
| back | 5.15 | 5.27 | 5.27 | 5.18 | 4.89 | 5.55 |
| left | 4.25 | 3.77 | 3.06 | 4.43 | 4.23 | 4.08 |
| right | 3.85 | 3.82 | 2.92 | 4.00 | 4.32 | 4.04 |
| up | 3.40 | 3.49 | 3.01 | 3.14 | **2.78** | 3.26 |
| down | 3.61 | 3.45 | 3.92 | 3.48 | 3.51 | 3.30 |

Every cell in this table is now uncensored, including the unablated
reference's `back` (originally `>5.0`, resolved by the extension in Section
5 to 5.15). `back` is the direction every arm in this study tolerates best —
every v50 in the row is above 4.85 m/s, against a next-highest row (`fwd`) that
tops out at 4.68.

### Delta-v50 vs unablated (m/s, negative = worse)

| direction | no_velocity | no_footsteps | no_height | no_gait | no_grf |
|---|---|---|---|---|---|
| fwd | -0.10 | -0.85 | **+0.27** | **+0.26** | **+0.24** |
| back | +0.12 | +0.12 | +0.03 | **-0.26** | **+0.40** |
| left | -0.48 | -1.19 | **+0.18** | -0.02 | -0.17 |
| right | -0.03 | -0.93 | **+0.15** | **+0.47** | **+0.19** |
| up | **+0.09** | -0.39 | -0.26 | **-0.62** | -0.14 |
| down | -0.16 | **+0.31** | -0.14 | -0.10 | -0.31 |

`back` is a fifth direction, alongside `fwd`/`right`/`down`, where at least one
channel's removal *helps* rather than hurts — `no_grf` gains the most here
(+0.40), `no_gait` is the only channel that costs `back` recovery (-0.26).

---

## 7. Signed effects — four of five channels are not uniformly costly

**`no_footsteps` reproduces the archived study's foothold inversion.** Removing
the footstep residual costs recovery in every direction except `down`, where
it *helps* by +0.31 m/s (73.4% vs 67.2% pooled survival) — the same signed
pattern the eval-time-only study found (there: -1.74 m/s left, +1.14 m/s
down). This replicates under a completely different removal mechanism
(trained out, not masked out), which is strong evidence the effect is a real
property of the footstep residual's calibration for downward pushes, not an
artifact of either evaluation method.

**`no_height` shows a *new* signed pattern the archived study could not see**,
because there it was pooled into a single near-zero number (-0.59) and called
recovery-silent. Trained out from scratch, it **helps** `fwd` (+0.27), `left`
(+0.18) and `right` (+0.15) while costing `up` (-0.26) and `down` (-0.14).
Pooled, these roughly cancel (-0.56 SCORE delta) — exactly the averaging trap
the archived study's own figure notes warned about for the footstep channel
(`figD_channel_facets.pdf`: "this deliberately does not average over
direction... the foothold panel read as a mild regression because the down
gain cancelled the lateral losses"). The same trap applies here: **do not cite
`no_height`'s pooled SCORE as "the height residual doesn't matter."** It
matters in opposite directions in the lateral/forward plane versus the
vertical plane, and the pooled number hides that entirely.

**`no_velocity` is comparatively flat and small** — every direction is within
0.5 m/s of the reference, with `up` marginally *improving* (+0.09) and `left`
the worst-hit (-0.48). No direction shows the >10pp-at-a-rung threshold used
in Section 8 more than once.

**`no_gait` reproduces the archived study's single strongest directional
finding: gait rate is specifically a vertical-recovery channel.** The archived
study found gait rate's largest effect at `up` (-0.89 m/s, -25.9%, the single
biggest per-direction number in that entire study). This study finds the same
direction is by far `no_gait`'s worst (-0.62 m/s v50, the single largest delta
in this document), with a visible cliff in the raw curve: 89% survival at
2.5 m/s collapsing to 20% at 3.0 m/s (Section 5) — a discontinuity no other
channel-direction pair in this study shows. Both methods agree `up` is where
gait-rate modulation matters most; they disagree on magnitude (-0.62 here vs
-0.89 there) and on `fwd` (+0.26 here vs -0.73/-16.2% there — opposite signs).
Given n=1 seed here against n=3 there, the direction-of-effect agreement on
`up` is the more trustworthy part of this comparison; the `fwd` sign flip
should not be over-read without a seed-resolved re-run.

**`no_grf` is the one channel where training-time ablation costs *more*
than eval-time-only masking** (Section 9) — its own per-direction pattern is
otherwise unremarkable: small, mixed-sign deltas everywhere, largest at `down`
(-0.31) and `right` (+0.19), none individually significant at n=1.

---

## 8. Where each channel starts to matter

Lowest rung at which an arm falls 10+ points below the unablated arm at the
same rung. `--` means it never does, anywhere the two curves overlap.

| channel | fwd | back | left | right | up | down |
|---|---|---|---|---|---|---|
| `no_velocity` | -- | -- | 3.0 | -- | -- | 3.0 |
| `no_footsteps` | 3.0 | 4.0 | **2.5** | **2.5** | 3.0 | -- |
| `no_height` | -- | -- | -- | 3.0 | 3.0 | 3.0 |
| `no_gait` | -- | 4.5 | 4.5 | -- | **2.5** | 3.5 |
| `no_grf` | -- | -- | 4.0 | 3.0 | 3.0 | 3.0 |

`no_footsteps` and `no_gait` are the only channels that separate below 3.0
m/s — `no_footsteps` in the two lateral directions (consistent with the
footstep residual's role in lateral foothold placement), `no_gait` in `up`
alone (consistent with Section 7's cliff at 2.5→3.0 m/s).

---

## 9. Training-time ablation vs eval-time-only masking

Direct comparison, all five channels, same 60-cell grid and scoring, against
the archived study's 3-seed-pooled numbers (`docs/controller/docs/_archive/CHANNEL_MASKING_STUDY_SUPERSEDED.md`).

| channel | proper training-ablation SCORE (this study, 1 seed, n=100) | Δ from unablated | eval-time-only SCORE (archived, 3-seed pooled, n=192) | Δ from unablated |
|---|---|---|---|---|
| `no_velocity` | 75.07 | **-2.36** | 74.17 | **-3.25** |
| `no_footsteps` | 66.60 | **-10.83** | 64.70 | **-12.71** |
| `no_height` | 76.87 | **-0.56** | 76.82 | **-0.59** |
| `no_gait` | 76.32 | **-1.11** | 67.93 | **-9.49** |
| `no_grf` | 75.93 | **-1.50** | 77.07 | **-0.34** |

**Reading this — the pattern from the first three channels does *not* hold
universally:**

1. **`no_height` agrees almost exactly between the two methods** (-0.56 vs
   -0.59). A channel whose pooled effect is genuinely small reads the same
   whether it is trained out or masked out after the fact — reassuring, and
   consistent with Section 7's finding that the smallness is a real
   cancellation, not a measurement artifact of either method.
2. **`no_velocity`, `no_footsteps`, and especially `no_gait` cost *less* under
   proper training-time ablation** than under eval-time-only masking (2.36 vs
   3.25 points; 10.83 vs 12.71 points; and most dramatically **1.11 vs 9.49
   points for gait rate — an 8.5-fold difference**, the largest gap in this
   table by far). This is the direction Section 3 predicts: a policy that
   never had a channel adapts its use of the remaining channels during
   training, whereas a policy that learned to rely on a channel and then has
   it yanked at inference pays an additional, pure distribution-shift penalty
   on top of the channel's real contribution. Gait rate is the clearest
   demonstration of this in the whole study — the eval-time-only study called
   it the second-most-important channel (-9.49); trained out from scratch it
   is one of the least costly (-1.11), with its true, replicated effect
   confined almost entirely to `up` (Section 7).
3. **`no_grf` is the exception: it costs *more* under training-time ablation**
   (-1.50 vs -0.34). A policy that never learns force modulation appears to
   settle into a slightly less robust overall gait than one that learned it
   and then has it pinned at eval time — plausibly because the passive
   125 N/leg split (Section 2's neutral-value caveat) is a perfectly adequate
   *momentary* substitute for a trained policy's occasional force correction,
   but a worse permanent constraint to plan an entire gait around from step
   zero. This is the one channel where the eval-time-only number is **not**
   an upper bound on the training-time cost, and it should be reported as a
   genuine counter-example, not smoothed over.
4. **Net conclusion:** the eval-time-only method's ranking of channels by
   importance is not reliable — it overstates `no_gait` by nearly an order of
   magnitude and understates `no_grf`, while getting `no_velocity`,
   `no_footsteps`, and `no_height` roughly right in relative terms. A paper
   citing channel importance should use the training-time numbers in Section
   4, not the archived study's, and should note this divergence explicitly
   rather than treating the two methods as interchangeable.

---

## 10. Caveats and limitations

- **n=1 seed, all five channels.** No seed-sd, no confidence interval, for any
  number in this document. The archived study's own seed-sd (0.45-1.62 points
  across its five channels) is comparable in size to several of the deltas
  above — Section 4's ranking below `no_footsteps`, and Section 9's `no_grf`
  counter-example in particular, should not be treated as settled until
  re-run across seeds 1 and 2.
- **n=100 vs n=192/cell.** Smaller sample than the archived study; binomial
  noise per cell is correspondingly larger (a single-cell 95% CI at 50%
  survival is roughly ±10 points at n=100 vs ±7 points at n=192).
- **Single training run per channel, no restarts.** A from-scratch PPO run's
  outcome depends on initialization; without repeats there is no way to
  separate "this channel's true cost" from "this particular run's luck".
- **`no_grf`'s neutral value is a commanded midpoint, not an absence** (Section
  2) — its number, once collected, measures the cost of losing force
  *modulation*, not the channel outright. Same caveat the archived study
  carried for the same reason.
- **This document compares against `epsilon_s0` only**, one seed of the
  unablated arm, not the archived study's 3-seed-pooled unablated reference
  (77.41). The two references agree closely (77.43 vs 77.41) but are not the
  same collection.
- **Force-RNG seed base differs between the reference and the five ablated
  arms.** `epsilon_s0_n100`'s cells (Section 1) were collected at force-seed
  base 100, matching the frozen paper ladder's evaluation-seed schedule; the
  five ablated arms here (and the `back`-direction extension in Section 5)
  use base 42, `run_ours_ladder.py`'s hardcoded development seed. Both are
  fixed, deterministic seeds rather than a distribution to average over, so
  this is a difference in *which* fixed disturbance realizations were drawn,
  not in sample size or protocol — but it means no comparison in this document
  is a perfectly seed-matched pair. A seed-100 re-run of the five ablated arms
  would close this gap.

---

## 11. Harness changes

All default-inert — every existing caller of these files is unaffected because
the new behaviour requires an explicit new flag.

| file | change |
|---|---|
| `envpool/examples/common/action_ablation.py` (new) | `ActionAblationWrapper` (`VecEnvWrapper`) masks one of the 5 channel groups to its neutral value in `step_async`, before the action reaches the simulator. Index mapping copied verbatim from `core/_rl_eval.py::apply_action_ablation` and verified byte-identical for the 5 shared modes (`zero_grf`, `no_velocity`, `no_footsteps`, `fixed_height`, `fixed_gait`) |
| `envpool/examples/train.py` | new `--action-ablation` flag; wraps the env with `ActionAblationWrapper` right after `setup_environment()`, before `VecMonitor`/`VecNormalize`, so the masked action is what both the simulator and the PPO rollout buffer see |
| `quadcontrol/evaluations/tests/sweep.py` | new `--action-ablation` CLI flag, threaded to `runner.run_cell(action_ablation=...)`. `core/runner.py` already implemented and recorded this end-to-end (`cell_meta.json`'s `action_ablation` key, the argument passed into the in-container `_rl_eval.py` invocation) but no CLI path had ever exposed it — a pre-existing gap unrelated to training |
| `quadcontrol/evaluations/run_ours_ladder.py` | new `--action-ablation` flag, forwarded into `run.py sweep`'s `common` args, so a training-time-ablated checkpoint is evaluated with the **same** channel held neutral at inference — otherwise the untrained head's arbitrary, never-optimized output for that channel would reach the simulator uncontrolled |
| `experiments/archive/run_ablation_train.sh` (new) | per-channel driver: train from scratch → n=100 ladder eval (same `--action-ablation` mode) → score. Chains all three stages so no manual hand-off is needed |

---

## 12. Reproduction

```bash
# Train one channel from scratch (seed 0, current recipe, ~3h15m solo / ~5-6h contended)
cd envpool
./run_ablation_train.sh no_velocity   # or: no_footsteps, fixed_height, fixed_gait, zero_grf

# Or drive the stages by hand:
docker exec envpool-dev bash -lc "cd /app/envpool && python3 -u examples/train.py \
  --sim-config-path /app/quadcontrol/config/robots/sim/envpool_train_ramp123.toml \
  --seed 0 --num-envs 256 --randomize-init --action-ablation no_velocity \
  --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 1000000 \
  --std-max 0.30 --std-min 0.05 --ent-coef 0.05 --learning-rate 1e-5 \
  --total-timesteps 85000000 --force-new \
  --tb-log-dir ./data/ablation_train_no_velocity_s0/tb \
  --model-save-path ./data/ablation_train_no_velocity_s0/quadruped_ppo_model"

cd quadcontrol/evaluations
python3 run_ours_ladder.py \
  --model /app/envpool/data/ablation_train_no_velocity_s0/quadruped_ppo_model.zip \
  --action-ablation no_velocity \
  --run-dir 20260916_ablation_train_no_velocity_s0_n100 --runs 100
python3 ladder_score.py 20260916_ablation_train_no_velocity_s0_n100
```

The v50/delta-v50/10pp tables in this document were computed directly from
each cell's `summary.csv` (`survived` column), not from the pooled log lines
alone — the pooled `SCORE` output only covers the frozen 0.5-5.0 m/s grid,
while v50 uses every rung collected by the adaptive climb.

---

## 13. Provenance

Checkpoints (`envpool/data/ablation_train_<channel>_s0/quadruped_ppo_model.zip`):

| channel | sha256 |
|---|---|
| `no_velocity` | `5f2079d8c41c239913e282fc48087a6721f33ba718dbc44a878679e127545c9e` |
| `no_footsteps` | `4be5bd41807be14e85358b6e0faaf53bb00d6bcd478d7748e6579fd149e9b2ec` |
| `fixed_height` | `33c66bb415d608c13f1004657ea32878575b9555437e397dcce9c94971327d06` |
| `fixed_gait` | `23f8ff13b0f9e65a9b4976c29321a74ea2504466f6fb78f9aa0eaed118d6268d` |
| `zero_grf` | `04884926578481043f902a1b0758037ae393be66dda1a6288a8a1318e913f46a` |

Simulator: `431313637a168865c3577692a8aeb365d744dfa7a8d3c734910df403a2e3a71f`,
pinned across training and evaluation for every channel.

Full per-episode ladder data:
`quadcontrol/evaluations/results/20260916_ablation_train_<channel>_s0_n100/`.
Training console logs and wrapper logs: `envpool/data/ablation_train_<channel>_s0_console.log`,
`envpool/data/run_ablation_train_<channel>_s0.log`.

**Reference `back`-direction extension** (Section 5/6): five additional cells
added to `quadcontrol/evaluations/results/20260914_epsilon_s0_n100/rl_ours/`
(`back_5p5mps` through `back_7p5mps`), same checkpoint
(`envpool/data/epsilon_s0/quadruped_ppo_model.zip`,
`fdc9cbee4cd5f3299910c26b77f8e51f7a47db9df2384134b6ca74a680e6e369`), same
protocol as the existing cells (seed 100, `add`, `body_latched_at_onset`,
`--randomize-init`, `--survival-only`, n=100). Added via `--skip-existing`, so
no pre-existing cell in that directory was modified.

---

## 14. Nominal cost of transport (n=5, full traces)

**Status: preliminary, n=5.** The survival-only mode used everywhere else in
this document records no `mechanical_cot_abs`, `torque_rms_Nm`, or tracking
columns (`core/_rl_eval.py`'s vectorised path skips them by design). This
section fills that gap with a small full-trace collection: `noforce` (no
disturbance) only, n=5 episodes/arm, all 5 ablated channels plus the
unablated `epsilon_s0` reference, each on its own already-established seed
(42 for the ablated arms, 100 for `epsilon_s0` — the same seed mismatch
flagged in Section 10). Run-dirs: `evaluations/results/20260916_ablation_cot_n5_<arm>/`.

| arm | mechanical CoT | mean power (W) | torque RMS (Nm) | peak torque (Nm) | tracking pos RMSE x (m) | realized vx (m/s) |
|---|---|---|---|---|---|---|
| unablated | 0.946 | 96.01 | 7.21 | 45.43 | 0.0114 | 0.688 |
| `no_velocity` | 0.524 | 60.28 | 5.99 | 25.20 | 0.0434 | 0.781 |
| `no_footsteps` | 0.493 | 57.69 | 4.56 | 23.25 | 0.0253 | 0.795 |
| `no_height` | 0.931 | 96.40 | 7.06 | 45.43 | 0.0277 | 0.703 |
| `no_gait` | 0.802 | 85.36 | 7.18 | 36.38 | 0.0242 | 0.722 |
| `no_grf` | 0.647 | 83.44 | 6.50 | 28.58 | 0.0222 | 0.876 |

Per-episode spread is tight within every arm (e.g. unablated CoT ranges
0.921-0.997 across its 5 episodes) — these are not noisy numbers at this
sample size, and the between-arm differences look systematic rather than
random.

**This table cannot be read as a clean efficiency ranking, and should not be
cited as one.** The realized forward speed (`vx`) differs substantially
across arms — 0.688 to 0.876 m/s — despite every arm receiving the same
nominal forward-speed command. Mechanical CoT is speed-dependent (locomotion
CoT curves are typically U-shaped in speed, not flat), so an arm with lower
CoT here may simply be walking closer to its own efficient-speed band, not
"cheaper" in any channel-independent sense. Before this table supports a
claim like "removing footsteps makes locomotion cheaper," the comparison
needs to control for realized speed — either by matching arms at the same
measured vx (interpolating between two commanded-speed points) or by
adding a fixed-vx controller mode. Neither is implemented; do not extrapolate
past what is shown here.

**Two things are directly interpretable without a speed correction:**

1. **Peak torque hits the exact 45.43 Nm knee limit** (`metrics.py`'s
   `TORQUE_LIMIT_NM[2]`) for both `unablated` and `no_height`, and only those
   two — every other arm's peak stays well under. Read this as a torque
   saturation event in at least one of five episodes for these two arms,
   not as a hard ceiling all five arms share; whether it recurs needs a
   larger n.
2. **`no_footsteps` and `no_velocity` have the lowest torque RMS and peak
   torque of all six arms** (4.56/23.25 and 5.99/25.20 Nm respectively,
   against 6.50-7.21/28.58-45.43 for the rest) — consistent with both
   channels being active-correction channels whose removal leaves a
   calmer, lower-effort nominal gait, independent of the speed confound
   above (a calmer gait at a higher realized speed is, if anything, a
   stronger result than the same finding at matched speed would be).

**Caveats specific to this table**, on top of Section 10's general ones:
n=5 only; no confidence interval possible; `noforce` and full-trace mode are
a different execution path from the n=100 survival ladders in Sections 4-9,
so this table's episodes are entirely independent draws, not a subset of
them; the seed-100-vs-42 mismatch (Section 10) applies here too.
