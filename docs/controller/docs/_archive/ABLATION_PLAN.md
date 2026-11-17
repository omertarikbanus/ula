# Ablation and interface-mechanism plan

**Created:** 2026-09-14
**Status:** proposal. Nothing in this file has been run. Every unspecified
value is marked `DECIDE` and must be fixed by the user before collection.

Scope: the experiments that show *how the hierarchical interface works*, plus
the baseline comparisons they are read against. The primary three-arm survival
ladder defined in `ICRA_PAPER_REFERENCE.md` is assumed to be collected
separately; this plan reuses its cells rather than duplicating them.

---

## 0. Blockers

Nothing below may be collected as paper data until these clear.

| # | Blocker | Effect if ignored |
|---|---------|-------------------|
| B1 | `common_fall_v1` implements contact/attitude, not the intended `[0.20, 0.75]` m height band, on truth-enabled and vectorized-RL paths | Every survival number in every experiment here is scored by the wrong rule |
| B2 | `zero_grf` is not a neutral command (§2) | The GRF ablation measures the wrong thing and would be read as the strongest channel |
| B3 | Epsilon seeds 1 and 2 are not trained; only `epsilon_s0` is complete | No seed-level variability; n=1 method replication |
| B4 | Allocation of eval seed ids 100–115 into n=100 is undecided | Ablation and baseline cells are not seed-comparable |
| B5 | `tests/ablation.py` exposes no `--seed`, so every ablation cell silently runs at the historical default 42 | Ablation cells are not on the paper's evaluation-seed schedule |

B1, B4 and B5 are shared with the main ladder. B2 and B3 are specific to this
plan.

---

## 1. Verified action interface

Read from `MdlRLCommandSource::applyCommand_()` and `RLConstants`
(`kActionDim = 25`). This is the ground truth the ablations must respect.

| idx | channel | mapping | limit | neutral action value |
|-----|---------|---------|-------|----------------------|
| 0,1 | body velocity residual vx, vy | linear | `±_policy_linear_limit` = 0.5 m/s | `0` |
| 2 | yaw-rate residual | linear | `±_policy_yaw_limit` = 0.3 rad/s | `0` |
| 3+3k, 4+3k | stance GRF Fx, Fy, leg k | linear | `±_force_xy_limit` = 50 N | `0` |
| 5+3k | stance GRF Fz, leg k | linear to `[0, 250]` N | `_force_z_max` = 250 N | **none exists** |
| 15+2k, 16+2k | footstep residual x, y, leg k | `× _residual_xy_scale` = 0.5 | then clamped by `kPRelMax` = 0.30 m | `0` |
| 23 | body-height residual | linear | `±_height_residual_limit` = 0.05 m | `0` |
| 24 | gait phase delta | linear to `[0, kMaxPhaseDelta]` | `kMaxPhaseDelta = 2 × kDefaultPhaseDelta` | `0` → `kDefaultPhaseDelta` |

Leg order `k = 0..3` is FR, FL, RR, RL.

---

## 2. Neutral-value audit of the existing ablations

`core/_rl_eval.py::apply_action_ablation` docstring says it replaces a group
with "its neutral/zero command". Four of six do. Two do not.

| mode | what it writes | is it neutral? |
|------|----------------|----------------|
| `no_velocity` | idx 0:3 = 0 | **yes** — zero residual on the commanded body velocity |
| `no_footsteps` | idx 15:23 = 0 | **yes** — falls back to the planner's nominal Raibert target |
| `fixed_height` | idx 23 = 0 | **yes** — zero height residual, stance height = the MPC baseline's own knob |
| `fixed_gait` | idx 24 = 0 | **yes** — maps to exactly `kDefaultPhaseDelta` |
| `zero_grf` | Fx,Fy = 0 and **Fz action = −1 → 0 N** | **no** |
| `zero_action` | all 25 = 0, so **Fz action = 0 → 125 N/leg** | **no** |

### Why `zero_grf` is wrong

`MdlRLLocomotionState.cc` assigns `cmd.Fr_des[leg] = foot_forces.forces[leg]`
for legs in contact. The GRF channel is a **replacement**, not a residual on a
model-based force — there is no MPC force solution wired into this path to fall
back to. So `zero_grf` commands the WBIC to produce **zero reaction force on
every stance leg**. That is a physically absurd command, not the removal of a
learned contribution. Any resulting collapse says nothing about what the policy
learned.

`zero_action` has the mirror defect: action 0 maps to 125 N per leg, against a
per-leg static share of about 73.7 N in trot (15.017 kg × 9.81 / 2 stance legs).
It commands a fixed 1.7× overpush regardless of state.

### Required fix (B2) — `DECIDE`

The GRF ablation needs a defensible substitute. Three candidates:

- **(a) static-equilibrium fallback.** Distribute body weight over the legs
  currently in stance: `Fz = m·g / n_stance`, `Fx = Fy = 0`. Simple, needs no
  new wiring, defensible as "the model-based default a non-learning controller
  would use". Recommended.
- **(b) convex-MPC force solution.** Wire `MdlConvexMPC`'s own `Fr_des` into
  `MdlRLLocomotionState` and use it when masked. Strongest scientifically — it
  is literally "replace the learned force with the model-based one" — but it is
  real integration work and changes the execution path.
- **(c) policy's own nominal mean.** Freeze at the mean GRF the unablated policy
  emits in undisturbed walking. Isolates *reactivity* rather than the channel.

These answer different questions. (a) and (b) ask "does learning the force help
over the model-based default"; (c) asks "does modulating the force during
recovery help". **User decision required.** Whichever is chosen, `zero_action`
must use the same substitute for indices 3–14.

---

## 3. Harness gaps to close before collection

All in `tests/ablation.py` unless noted.

| # | Gap | Change |
|---|-----|--------|
| H1 | no `--seed` | add; thread to `velocity_kick(..., seed=)`; without it every cell is seed 42 (B5) |
| H2 | single `--impulse` only | accept `--impulses a,b,c` and loop, so one invocation covers a ladder |
| H3 | no `--survival-only` / `--trace-runs` | expose both; `run_cell` already supports them |
| H4 | `--runs` default 15 | paper cells need the decided n (§4) |
| H5 | `_variants()` has no entry for the fixed GRF neutral | add `grf` → new mode name once §2 is decided |
| H6 | `action_metrics()` covers only footstep + vres channels | extend to GRF, height, phase so P3 is computable |
| H7 | no ablation plotting path | new `ablation_plots.py` on `core/pubstyle.py` |

H1 and H5 are correctness. H2–H4 are ergonomics but decide the wall-clock.

---

## 4. Experiments

Common to all: environment `QuadrupedWBC-v0`; disturbance `velocity`;
`--push-semantics add`; `--force-frame body_latched_at_onset`; onset a uniform
gait phase after 3 cycles; scoring window 5.5 s post-disturbance; survival rule
per B1 once fixed.

**Parent checkpoint (all experiments), only completed Epsilon seed:**

```
envpool/data/epsilon_s0/quadruped_ppo_model_ckpt_85016320.zip
  sha256 82083cb577c8927fdf675c6926033df0ae9db8df447e6925588387884096323e
envpool/data/epsilon_s0/quadruped_ppo_model_ckpt_85016320_vecnormalize.pkl
  sha256 404c1a755e478e778ff4eafa5bbd26962a6d9dd49df07d0a9379733a947372c1
```

Training config `envpool_train_ramp123`, 85,016,320 steps, lr 1e-5, ent_coef
0.05, 256 envs — the recipe in `run_ramp123.sh`, unchanged. Seeds 1 and 2 must
be trained by the same script before any of this is reported as a three-seed
result (B3). **No training parameter is changed by this plan.**

Magnitudes are drawn **only from the frozen paper grid** (0.5–5.0 m/s in 0.5
steps) so the unablated arm and both baselines are reusable from the main
ladder instead of re-run.

---

### Experiment A — channel-removal ladder (the mechanism experiment)

**Tests.** Which level of the hierarchy produces the recovery advantage, and
whether the answer differs by disturbance direction.

**Success criterion.** At least one channel shows a Δv50 confidence interval
excluding 0 in at least one direction. A flat result is publishable and would
mean the benefit is distributed across channels rather than localized.

| field | value | source |
|---|---|---|
| controller | `ours` only; Kim and Rudin enter as reference lines from the main ladder | plan |
| variants | 5 ablated: `no_velocity`, `no_footsteps`, `fixed_height`, `fixed_gait`, `<grf-neutral>` | plan |
| unablated arm | **reused** from the main Tier-1 sweep, not re-run | plan |
| directions | fwd, back, left, right, up, down | ICRA doc |
| magnitudes | `DECIDE` — proposed 1.5, 2.0, 2.5, 3.0 m/s (4 rungs bracketing v50) | **not user-specified** |
| n per cell | `DECIDE` — proposed 50 | **not user-specified** |
| eval seeds | per B4 allocation, identical to the main ladder | ICRA doc |
| trace mode | `--survival-only` | plan |
| output | `results/ablation_channel_<variant>/` | harness |

Cells: 5 × 6 × 4 = 120. Episodes: 6,000 per training seed.
Wall clock at 6.8 s/episode: **≈ 11.3 h per seed**, ≈ 34 h for three seeds.

If that is too long, the cheapest reductions in order: n 50→30 (6.8 h/seed);
drop `up` (9.4 h/seed); 4 rungs→3 (8.5 h/seed). Dropping directions is the
least attractive — the lateral and vertical rows are where the claim lives.

---

### Experiment B — nominal cost of each channel

**Tests.** What each channel is worth in *undisturbed* walking. Directly feeds
the "without sacrificing nominal performance" claim, which currently has no
supporting figure.

**Success criterion.** Descriptive; establishes whether any channel is
recovery-only (no nominal effect) or load-bearing for nominal gait.

| field | value |
|---|---|
| cell | `noforce`, 0.7 m/s forward command |
| variants | same 5 ablated + reuse of unablated nominal cell |
| n | `DECIDE` — proposed 30 |
| trace mode | **full traces** — CoT, torque, power, tracking all require them |
| lateral/yaw command | `DECIDE` — ICRA open question #3, unresolved |
| trial duration | `DECIDE` — ICRA open question #4, unresolved |

Episodes: 150 per seed. At 12.2 s/episode: **≈ 30 min per seed**.

Cheap, and it is the only experiment here that bears on the no-sacrifice claim.
Blocked on open questions 3 and 4, which are not mine to answer.

---

### Experiment C — interface-usage traces (no ablation)

**Tests.** What the policy actually does with each channel during recovery.
Descriptive, not causal — Experiment A supplies causality.

| field | value |
|---|---|
| controller | `ours`, unablated |
| directions | all six |
| magnitudes | `DECIDE` — proposed 2.0 and 3.0 m/s |
| n | 10 full traces per cell |
| trace mode | full traces |

Episodes: 120 per seed. At 12.2 s/episode: **≈ 24 min per seed**.

Feeds P3, P4, P5, P6. Requires H6 (extended `action_metrics`).

---

### Experiment D — all-channel sanity arm (optional)

One magnitude × 6 directions × n=30 with every channel at its neutral value.
This is the "structured stack with no learned residual" reference: it should
land near Kim, and if it does not, the interface is doing something the
ablations should account for. 180 episodes, ≈ 20 min per seed.

Only meaningful after B2 is fixed — with today's `zero_action` it commands a
fixed 125 N/leg and is uninterpretable.

---

### Budget summary, per training seed

| Experiment | Episodes | Mode | Wall clock |
|---|---|---|---|
| A channel ladder | 6,000 | survival-only | 11.3 h |
| B nominal cost | 150 | full trace | 0.5 h |
| C usage traces | 120 | full trace | 0.4 h |
| D all-neutral | 180 | survival-only | 0.3 h |
| **Total** | **6,450** | | **≈ 12.5 h** |

Three seeds: ≈ 37 h, excluding the main three-arm ladder and excluding Epsilon
seeds 1–2 training. Serial only — `run.py` holds the simulator lock, and RL and
WBIC cannot run concurrently on LogServer 5500.

---

## 5. Plot catalogue

Style: `core/pubstyle.py` (serif, embedded TrueType, matched `.pdf`+`.png`).
Ablation variants are a 5-series set, so each carries a distinct marker **and**
dash pattern on top of colour — identity must not depend on hue alone.

| id | figure | source | experiment |
|----|--------|--------|------------|
| **P1** | Channel-ablation survival curves. 6 direction panels, 6 lines each (unablated + 5 ablated), Kim and Rudin as grey reference lines. x = Δv (m/s), y = survival, seed band. | `results/ablation_channel_*/` + main ladder | A |
| **P2** | **Δv50 heatmap.** 5 channels × 6 directions, cell = v50 shift vs unablated in m/s, diverging around 0, bootstrap CI annotated. The single figure that answers "which level of the hierarchy matters, and for what". | A + main ladder | A |
| **P3** | Channel-usage heatmap. Peak normalized action per channel group × direction × magnitude. Shows recruitment; pairs with P2's causality. | extended `action_metrics()` | C |
| **P4** | Cadence adaptation. Upper: phase delta vs time around onset, one line per direction. Lower: realized gait period vs Δv, with the `kMaxPhaseDelta` ceiling drawn. Also discharges the README's open risk that a policy at the ceiling reaches the skipped cycles early and lands the onset in the start-up transient. | trace CSVs | C |
| **P5** | Commanded vs WBIC-realized GRF, per leg, stance only, with friction-cone margin. Tests that the force channel is feasible rather than silently discarded by the QP. | trace CSVs | C |
| **P6** | Foothold scatter, body frame, per leg. Nominal vs disturbed, ours vs Kim, `kPRelMax` = 0.30 m circle drawn. Both planners share the clamp, so this shows whether the policy uses the same envelope differently. | trace CSVs | C |
| **P7** | Nominal-cost forest plot. Paired Δ(ablated − unablated) with CI for mech CoT, torque RMS, torque rate, tracking RMSE. Zero line = no cost. | `journal_metrics_long.csv` | B |
| **P8** | Matched recovery panel. Gait raster + height/roll/pitch, one representative episode per arm at a common magnitude, onset marked. | trace CSVs | A + main ladder |
| **P9** | Failure-mode stacked bars per variant and direction, from `failure_reason`. Separates "fell" from "left the height band" — needed while B1 is live, useful afterwards. | summary CSVs | A |

**Paper allocation.** P2 is the mechanism figure and should be in the main body
next to the three-arm survival figure. P4 or P6 earns a body slot if the Δv50
result points at cadence or footsteps respectively — pick after the data, not
before. P1, P3, P5, P7, P9 are supplementary. P8 is the qualitative anchor.

**Baseline comparisons.** Kim and Rudin appear in P1, P2 and P8 as reference
lines drawn from the main ladder. They are **not** re-run here, and this only
works if Experiment A's magnitudes, eval seeds, plant, and scoring rule are
identical to that ladder. If any of those drift, the reference lines must be
dropped rather than silently compared.

---

## 6. Decisions taken (2026-09-15)

All settled by the user. Recorded here because several are not recoverable
from the artifacts alone.

| # | Decision | Value |
|---|----------|-------|
| 1 | GRF neutral | **Action 0** for idx 3-14: Fx/Fy 0 N, **Fz 125 N/leg**. Not zero Newtons. Implemented in `core/_rl_eval.py::apply_action_ablation`; `zero_grf` is now a strict subset of `zero_action`. |
| 2 | Exp A rungs | 1.5, 2.0, 2.5, 3.0 m/s (from the frozen 0.5-step ladder) |
| 3 | Exp A n | **30** per cell (the n=50 answer was superseded by the n=30 logging answer; conflict raised and resolved by the user) |
| 4 | Exp A logging | **Full traces on every episode** (`--trace-runs == --runs`) |
| 5 | Exp A reference arm | **Not collected locally.** `--skip-reference`; the unablated arm comes from the ladder running on the user's other machine. Path/host to be supplied. |
| 6 | Exp B profile | Forward only, **0.7 m/s ± 0.05 jitter**, n=30, full traces |
| 7 | Exp B window | **15.5 s episode / 5.5 s scored** — the unchanged default, so no horizon override was needed |
| 8 | Evaluation seeds | Base **120**. Episode i uses `seed+i` (WBIC) or `seed+i+1` (serial RL), so n=30 spans 121-150. Chosen to sit clear of anything seen in training. |
| 9 | Main three-arm ladder | **Not run here.** It is being collected on the other machine. |

### Consequences to carry into the paper

- **The GRF ablation is not a "remove the learned force" experiment.** At action
  0 the policy still commands 125 N per stance leg, against a per-leg static
  share of about 73.7 N in trot. It measures the loss of *force modulation*
  around a fixed overpush, not the loss of the channel. State it that way.
- **Exp A has no locally collected reference.** Every Δv50 depends on an
  external unablated arm. If that arm's rungs, seeds, push semantics, build
  hash or fall rule differ, the ablated cells cannot be compared to it and the
  reference must be collected here instead (+720 episodes, ~2.1 h).
- **Exp A runs at the default 0.8 m/s command**, not Exp B's 0.7, so it matches
  the remote ladder. Only Exp B uses the 0.7 anchor.
- **`--nominal-speed` does not reach the Rudin PD command** (`pd_command_vx`
  still reads `initstate.NOMINAL_SPEED`). Irrelevant while Exp B is ours-only;
  it must be fixed before any Rudin nominal cell is collected at 0.7.
- **B1 is not fatal to this campaign.** Because every episode is archived with
  a full trace, survival can be rescored offline against the intended
  `[0.20, 0.75]` m height band once the rule is fixed. Collect now, rescore
  later; do not freeze survival numbers before B1 closes.

### Harness changes made for this campaign

All default-inert: every existing caller emits byte-identical configuration.
Verified by diffing `initstate.lines_for()` output against the pre-change
module over 10 (backend, seed) pairs, and by the 130-test suite.

| file | change |
|------|--------|
| `core/_rl_eval.py` | `zero_grf` -> action 0 (decision 1); `--nominal-speed`; `_ref_speed()` used for vx scoring and run metadata |
| `core/initstate.py` | optional `nominal_speed` on `perturbation()` and `lines_for()`, defaulting to `NOMINAL_SPEED` |
| `core/runner.py` | `nominal_speed` threaded to both backends; `--nominal-speed` appended to the container command only when set; recorded as identity key `nominal_speed_mps` in `cell_meta.json` |
| `tests/ablation.py` | `--seed`, `--impulses`, `--trace-runs`, `--survival-only`, `--nominal`, `--nominal-speed`, `--skip-reference`, `--run-dir`; timestamped result folders so a re-run never overwrites; `channels` feature; `grf` feature |

Pre-existing test failures in `test_plot.py` (`LABELS["B"]`) and
`test_journal_plots.py` (`fig_tracking_cot`, `fig_torque_power` renamed) are
unrelated to these changes; both modules are untouched.
