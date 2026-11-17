# Push recovery on a Go2 quadruped — experimental record

> **SUPERSEDED STUDY — NOT THE CURRENT ICRA PAPER DEFINITION.** This directory
> preserves the earlier 0.2 s force-pulse/Gamma5 study in N.s. The current
> paper studies the hierarchical residual-learning architecture using an
> instantaneous additive velocity-change protocol in m/s, the official
> three-seed Rudin baseline, and the current proposed-controller recipe. Start
> with [`../../../docs/ICRA_PAPER_REFERENCE.md`](../../../docs/ICRA_PAPER_REFERENCE.md).
> Do not transfer the headline values, claim ledger, controller artifacts, or
> protocol from this directory into the current paper.

Self-contained record of the experiments behind an IEEE ICRA submission on
residual reinforcement learning for quadruped push recovery. It is written for
someone who has **not** seen the codebase and who needs to write a paper from
this folder alone.

**No paper text is drafted here.** This is the evidence, the method, and an
explicit statement of what the evidence does and does not support.

---

## Start here

1. **`04_findings/claims.md`** — the claim ledger for this superseded study.
   It overrides other files only within this directory.
2. **`04_findings/limitations.md`** — usable directly as a limitations section.
3. **`03_results/j50_ladder/`** — the principal result.

If you read nothing else, read the claim ledger. Several conclusions in this
project reversed between the preliminary 32-episode measurements and the
128-episode ones, and earlier documents in the wider repository still carry the
superseded versions.

---

## The study in one paragraph

A learned policy outputs a 25-dimensional **residual** on top of a working
WBIC + convex-MPC quadruped controller — velocity commands, per-leg foot
forces, footstep offsets, body height and gait rate — and the model-based stack
still computes the joint torques. Three arms are compared on one impulse
ladder: the model-based controller alone, the residual policy, and an
end-to-end RL policy that outputs joint positions directly. Each is subjected
to a 0.2 s impulsive push at the trunk in each of six body-frame directions,
across a ladder of impulse magnitudes, 128 episodes per cell. The outcome
measure is survival: the base stays within a height band for 5.5 s after onset.
The question is where, and by how much, the residual extends the baseline's
push resistance — and whether an end-to-end policy would have done it anyway.

**Headline outcome.** The residual raises the 50%-survival impulse by **≈1.7×
on both lateral axes** and **1.11× downward**; it is a tie upward and a
marginal loss forward and backward. But the more consequential result is that
forward — where the 50% threshold barely moves — the residual converts the
baseline's hard capability cliff into graded degradation: at 64 N·s the
baseline fails all 128 episodes and the policy survives 31 of them. The
end-to-end baseline does not reproduce the lateral result (S9), but it beats
both arms backward and upward, and two caveats bound that comparison hard
(N7, N8).

---

## The three arms, named

| arm | what it is | role |
|---|---|---|
| **Kim et al.** | MPC + WBIC, model-based | the baseline. "The baseline" unqualified always means this |
| **Ours** | residual RL on top of it — `gamma5@4M` | **the method**; every headline number |
| **Rudin et al.** | end-to-end RL, `unitree_rl_gym` Go2 recipe, reproduced exactly | the "would this have happened anyway?" control |

**gamma7 and Delta are variants of Ours, not further arms** — a second seed
(S7) and a privileged-critic ablation (S8). Do not present them as a leaderboard
of five controllers.

**Every headline number is `gamma5@4M`, and only `gamma5@4M`.** Three residual
policies were measured on this ladder, and taking each direction's best across
them would inflate the lateral figure to 1.77× and the downward figure to 1.16×.
That is a selection artifact — a per-direction maximum over models is a property
of no model — and an earlier version of this record did exactly that. It has been
corrected.

---

## Layout

| path | contents |
|---|---|
| `00_system/` | platform, baseline controller, residual formulation (obs/action spaces) |
| `01_training/` | PPO config, reward, environment and run provenance for the residual arms; `rudin_recipe.md` for the end-to-end arm |
| `02_protocol/` | push injection, survival definition, statistics, **comparability rules** |
| `03_results/` | measurements, one directory per experiment |
| `04_findings/` | claim ledger and limitations |
| `data/` | flat machine-readable CSVs of every reported number |
| `models/` | every evaluated checkpoint, hash-matched to the run metadata |
| `deprecated/` | superseded results, retained with the reason each was withdrawn |
| `scripts/` | the drivers and analyses that produced the runs |

### Results index

| directory | what it measures | status |
|---|---|---|
| `03_results/j50_ladder/` | principal shared-ladder result, 6 directions × 7 rungs × 3 controllers × 128 eps | complete |
| `03_results/rudin_ladder/` | end-to-end RL arm on the same ladder, paired; two scoring rules | complete, 3 of 6 J50s censored (L13) |
| `03_results/failure_shape/` | what failure actually looks like, with post-boundary termination disabled | complete |
| `03_results/lr_symmetry/` | left vs right on one shared ladder, paired; determinism check | complete |
| `03_results/wbic_baseline/` | the preserved baseline and its protocol sensitivity | complete |
| `03_results/checkpoint_trajectory/` | capability across training checkpoints | complete |
| `03_results/delta_ladder/` | privileged-critic variant on the same ladder, paired | complete |

### Data files

| file | contents |
|---|---|
| `data/survival_cells.csv` | every principal-ladder cell: direction, impulse, controller, survivors, n, rate, Wilson interval |
| `data/j50.csv` | J50 per direction and controller with bootstrap intervals and ratios |
| `data/tail_tests.csv` | Fisher tests where the baseline is ≤10% |
| `data/monotonicity_violations.csv` | every upward step with its Fisher p |
| `data/survival_table.md` | the raw counts as a markdown table |
| `data/three_arm_cells.csv` | all three arms per cell, plus the end-to-end arm under legged_gym's fall rule |
| `data/three_arm_j50.csv` | three-arm J50 with bootstrap intervals, ratios and **censoring flags** |
| `data/three_arm_cell_tests.csv` | Rudin vs Kim and vs Ours per cell, Fisher with **Holm correction** |
| `data/three_arm_cells_n100.csv`, `data/three_arm_j50_n100.csv` | the same at n=100 (a prefix of the 128-episode cells, not a separate run) |
| `data/raw/` | **per-episode** summaries, force audits and provenance for all four ladder runs |
| `data/delta_cells.csv`, `data/delta_analysis.txt` | Delta's 42 cells and full analysis output |

---

## Five things a paper draft is most likely to get wrong

1. **The policy does not output torques.** It outputs a residual to a
   model-based controller that still does the work. See
   `00_system/residual_formulation.md`. The *end-to-end* arm does output joint
   positions directly — do not describe the two the same way.

2. **The end-to-end arm runs on a weaker robot.** Its recipe sets a 35.55 N·m
   calf torque limit against the 45.43 N·m the other two arms use. Forward and
   downward — where it collapses — are the knee-dominated directions, so method
   and actuator limit are confounded. Claim N8 and limitation L12. A ~35 min
   re-run would settle it and has not been done.

3. **J50 and the survival curve disagree in the forward direction, and the
   curve is right.** Reporting only J50 would invert the study's most
   interesting conclusion. See claim S3. Three of the end-to-end arm's six J50s
   do not exist at all — the ladder does not bracket it (N7).

4. **The survival band is a specific choice, and it mismeasures a controller
   that stands near its edge.** The end-to-end arm walks at 0.207 m, 7 mm above
   the 0.20 m floor; the band under-credits it laterally and over-credits it
   upward by 77 episodes. Claim S10.

5. **The environment ids were renamed after the measurements.** Results were
   produced under `Humanoid-v4` in `humanoid.h` — an inherited upstream name for
   a quadruped task — which is why `cell_meta.json` still says so. The current
   ids are `QuadrupedWBC-v0` / `-v1` and `QuadrupedPD-v1` in `quadruped_wbc.h`.
   A paper must not describe any of this as a humanoid task.

---

## Reproduction

The container is launched with `make docker-run`; EnvPool is built and
installed inside it with `make run`. Evaluations are driven through
`quadcontrol/evaluations/run.py`. The exact drivers are in `scripts/`:
`task1.py` (principal ladder), `lr_sym.py`, `delta_ladder.py`,
`rudin_ladder.py`, with analyses in `gen_results.py`, `lr_analyze.py`,
`delta_analyze.py` and `rudin_analyze.py`, and figures in `make_plots.py`.
`make_manifest.py` regenerates `MANIFEST.json` and should be run after any
change to this record.

`rudin_analyze.py` asserts that it reproduces the published Kim and Ours J50
values in `data/j50.csv` before writing anything, so an estimator or data drift
fails loudly rather than silently republishing.

**Do not use `evaluations/j50.py` to regenerate any J50 in this record.** Its
Firth fitter does not converge on this data and
`evaluations/analysis/j50_table.csv` — regenerated 2026-09-11 — disagrees with
this record on both residual and baseline arms, including an Ours downward
estimate of 17.77 N·s against the correct 101.96. Details in
`03_results/rudin_ladder/README.md`.

Baseline evaluation is strictly serial — the baseline and the serial RL path
both bind LogServer UDP 5500, and `quadcontrol/simulator_lock.py` is a
**non-blocking** advisory lock, so overlapping runs do not queue; the second
one dies. Budget roughly 19 minutes per 128-episode baseline cell against
seconds for a vectorised RL cell.
