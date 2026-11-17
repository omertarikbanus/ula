# Limitations

Written to be usable directly as the basis of a limitations section. Each entry
states the limitation, its concrete magnitude where measurable, and what it
does and does not invalidate.

---

**L1 — Simulation only.** No hardware experiment was run. State estimation uses
`cheater_mode = true` for **both** controllers, i.e. ground-truth state rather
than a filter over simulated IMU and encoders. The study measures control
capability under perfect state information and says nothing about robustness to
estimation error. Sim-to-real transfer is unaddressed.

**L2 — Ladder placement is a real and quantified source of J50 uncertainty.**
The bootstrap intervals express sampling error *at fixed rungs*, not
uncertainty from the choice of rungs. This has been measured directly: the
baseline's left J50 is 24.5 N·s on the ladder 10–46 and 22.0 N·s on the ladder
18–42, from a survival curve proven identical by episode-for-episode
re-measurement. The lateral improvement ratio moves correspondingly, 1.55× to
1.75×. **Budget roughly ±2 N·s from ladder placement**, on top of the sampling
interval. No J50 in this record should be quoted to better than that, and
ratios should be given to two significant figures at most.

**L3 — Checkpoint selection bias.** gamma5@4M was *selected* by sweeping
checkpoints and choosing the best; gamma7's evaluated model is simply the final
one. Selecting the maximum of several noisy estimates biases upward. The
selection was performed on earlier, lower-episode data and the 128-episode
result is a fresh measurement of the selected model, which limits but does not
eliminate the bias. gamma7 carries no such bias, and gamma7 is the stronger
policy on two of the three winning directions.

**L4 — The survival criterion is geometric and one-strike.** Survival is
`0.20 ≤ z ≤ 0.75` at every logged step in a 5.5 s window. It does not reference
orientation, tracking error, or effort. A single excursion fails the episode
even if the robot recovers. Both properties are measured rather than assumed:
7 of 96 episodes (≈7%) recover after an excursion, and 45 of 55 failures end
tipped past 40°, so the criterion tracks genuine falls (`03_results/failure_shape/`).
It nonetheless remains a specific choice, and the reported rates are rates
under *that* choice.

**L5 — Asymmetric episode termination.** Under EnvPool the RL episode ends the
instant z leaves the band; the native baseline log always runs the full window.
Survival scoring is unaffected (a one-strike rule gives the same verdict), but
the logs are not comparable in shape after the first boundary crossing. All
failure-mode comparisons therefore require `--run-past-unhealthy`, and any that
did not use it are invalid.

**L6 — No multiplicity correction.** 42 force cells × 3 controllers; 10 tail
tests and 108 monotonicity tests reported. Large effects (p < 1e-9) survive any
reasonable correction; marginal ones do not. Specifically `right 42 N·s`
(p = 0.0064) fails Bonferroni at 10 tests. Treat every p between 0.001 and 0.05
in this record as exploratory.

**L7 — One controller, corroborated by one other seed.** Every reported number
is gamma5@4M (seed 0). gamma7 (seed 21) is a second draw and reproduces the
*sign* of the effect in all six directions (claim S7), which is the strongest
statement two runs permit — but not the magnitude: the two differ by 15 points
forward and 12 backward, more than the entire downward effect. Between-policy
differences are additionally confounded with disturbance schedule, total steps
and checkpoint-selection method, so no claim about curriculum design is
supported (N5).

Concretely, this bounds what the paper may say. "The residual improves lateral
push resistance by ≈1.7×" is a claim about gamma5@4M that a second seed
supports directionally. "Residual RL improves lateral push resistance by 1.7×"
is a claim about the method, and two runs whose sagittal costs differ that
much do not establish it. Prefer the former phrasing throughout.

**L8 — Evaluation extrapolates well beyond the training disturbance
distribution.** Training used a uniform ceiling of ~20 N·s per axis; evaluation
reaches 46 N·s laterally, 64 N·s forward, 122 N·s downward. This is a genuine
generalisation result and is reported as such, but it means the most striking
tail findings (S3) sit 3–6× outside the training range, where behaviour is
least characterised.

**L9 — The reward's velocity reference is self-referential.** `xdot_ref` tracks
the policy's own commanded velocity including its residual, so the policy can
reduce its velocity penalty by changing what it asks for (bounded by a
±0.5 m/s clamp). The height reference is explicitly protected against the
identical exploit; velocity was not. This affects how the policy was *shaped*,
not how it was *scored* — the survival metric is independent of reward — but it
belongs in any description of the training objective.

**L10 — A single unexplained measurement anomaly remains.** The baseline's
upward survival curve rises significantly between 43 and 47 N·s (claim S4).
Injection error and cross-episode state accumulation are excluded; the cause is
hypothesised but not established (O2). Until it is, the baseline's upward
capability is characterised by a curve and not by a scalar.

**L11 — Provenance gap in early training stages.** gamma5 stages 1 and 2 wrote
no run manifest; their step counts are inferred from checkpoint filenames and
their learning rates from the config header. Stage 3 and all of gamma7 are
fully recorded. Weights are pinned by SHA-256 (`01_training/runs.md`), so the
*evaluated artefacts* are unambiguous even where their launch arguments are
not. The Rudin arm does not have this gap — it records both repositories' HEAD,
diffs and artifact hashes before its first step — but it has a different one
(L14).

**L12 — The end-to-end RL arm runs on a weaker robot than the arms it is
compared against.** Its recipe clips joint torque at the Go2 URDF efforts, giving
a **35.55 N·m calf limit against the 45.43 N·m** used by Kim et al. and Ours — a
22% weaker knee, applied by `quadruped_pd.h:380` to that arm only. Abad and hip
match. This is faithful to the recipe and unfaithful to the comparison: a reader
cannot separate "end-to-end RL recovers poorly forward and downward" from "this
policy had less knee torque", and forward and downward are precisely the
knee-dominated directions where it collapses. **No causal method-versus-method
claim is licensed in those directions.** The clean experiment — re-run that arm
at 45.43 N·m and report both — costs ~35 min and has not been run. Either run it
or confine the claim to "the recipe as specified, including its torque limits".

**L13 — Three of six directions have no J50 for the third arm.** The ladder was
placed to bracket the other two arms' crossings. Forward and downward the Rudin
arm is already below 50% at the lowest rung, upward still above 50% at the
highest, so those entries are censoring bounds (`<30`, `<70`, `>58`) and **no
ratio can be formed from them**. Extending the three ladders costs ~15 min.
Until then, report curves in those directions, not scalars.

**L14 — The third arm's per-cell provenance is weaker than the rest of the
record.** `runner.py:83` appends `.zip` to any model path that lacks it, which
predates `.pt` checkpoints, so all 43 cells record a nonexistent
`model_1500.pt.zip` and a `null` SHA-256, where every other cell in this record
pins its checkpoint by hash. The right file was loaded — `_rl_eval.py:432`
dispatches on the `.pt` suffix first — but for this arm identity rests on the run
directory and the copy in `models/`, not on the cell metadata. The same cells
record `run_past_unhealthy: false` while the environment in fact ran with
termination disabled (`_rl_eval.py:202`). Both are metadata defects, not
measurement defects; fix them before the next `.pt` run.

**L15 — One of the third arm's survival curves is non-monotone under the
secondary rule, unexplained.** Under legged_gym's fall rule, forward survival
runs 4, 0, 0, 0, 0, 0, **51** of 128 across 30 → 64 N·s. It is not a truncation
artifact (all episodes ran the full window) and it does not touch the primary
z-band result (all 51 also failed the band), but it is unexplained, and the
forward fall-rule column should not be reported as a result until it is. This is
a second instance of the pattern in L10 / claim O2.
