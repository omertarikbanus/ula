> **ARCHIVED — 2026-09-10.** Kept for provenance. Not current guidance.
> Renamed from `docs/archive/gamma-line-record.md`: it stopped describing current work once
> the Gamma line converged.
>
> Current documents: `docs/RL_ONLY_BASELINE_PLAN.md` (the active plan),
> `docs/OPEN_ITEMS.md` (what is still open), `evaluations/README.md` (the arms
> and the protocol).

# The Gamma line — how the RL+WBIC controller was arrived at

**Written:** 2026-09-07. **Archived:** 2026-09-10.

This is the record of Phases 1-3 and the Beta/Gamma training lines. Three things
in it are now out of date, and are corrected in the current documents rather
than edited in place here:

1. The reported RL+WBIC arm is **`gamma5_stage3` checkpoint `4000256`**, a
   mid-run checkpoint — not any model named below.
2. `X`, `Y`, `Z`, `Z2` and the whole Beta line are **retired and archived**
   (`envpool/data/_archive/retired_models/`); they cannot be evaluated on this
   build. Their J50 numbers below are historical record.
3. The onset mechanism changed on 2026-09-07 from a time window to a **gait
   phase**. Anything below referring to onset times, `GAIT_PERIOD_*` or
   `--rl-gait-period-X` describes deleted machinery.

The controller arms are now `kim` / `rudin` / `ours` — see
`evaluations/core/controllers.py`.

---


## Decision (still holds)

> Adding an RL layer on top of a WBC that doesn't work is not sensible.

That forced Phase 1 before any RL-vs-baseline comparison could mean anything.
Phase 1 is done now (below); the comparisons in this doc are trustworthy.

## Phase 1 — make the baseline stand (DONE)

The WBIC+MPC baseline survived only 10% of undisturbed runs (1/10). Root cause
was a 2 ms physics integration step colliding with WBIC's contact QP, not the
control rate: 500 Hz control at 1 ms physics gives the cleanest roll of
anything tested (`mean_roll` 0.0065 vs 1.5915 at 2 ms).

**Fix:** decouple the physics timestep from the control period. Both run at
500 Hz control; physics integrates at 1 ms. This is now pinned so it cannot
regress silently:
`evaluations/tests/test_parameter_parity.py::test_model_declares_its_timestep`
and `::test_both_pipelines_take_the_control_period_from_config`. WBIC now
survives 10/10 undisturbed. See `docs/force_curriculum_scale_bug.md` for the
measurement history.

## Phase 2 — restore parity (DONE)

The physics-step change changes the RL environment too; re-measured gait
periods and re-ran `test_parameter_parity.py`'s shared-parameter assertions
(now 37, up from 12 at last count) after every subsequent change. Currently
all passing. Gait periods are policy-specific and re-measured per checkpoint
(`evaluations/core/controllers.py` `GAIT_PERIOD_*`) -- a stale value compares
mismatched gait phases and manufactures a directional effect. Don't reuse one
across retrains.

## Phase 3 -- the comparison (ongoing, this is the Gamma line)

Full B-vs-RL sweeps, 6 directions, J50 per direction via
`evaluations/j50.py`. This is now producing real numbers against a baseline
that stands up -- see below.

---

## The Beta line (superseded by Gamma, kept for history)

| J50 (N.s) | Beta1 | Beta2 | Beta3 |
|---|---|---|---|
| fwd | 33.0 | 57.5 | 63.3 |
| back | 34.3 | 42.5 | 55.0 |
| left | 18.3 | 52.5 | 48.8 |
| right | 18.3 | 50.0 | 45.0 |
| up | 41.2 | 50.6 | 50.6 |
| down | >80 | 28.3 | 37.5 |
| **worst axis** | **18.3** | **28.3** | **37.5** |

Weights/logs/tensorboard traces: `envpool@beta` (`cbfde8d`, `d1febd4`,
`4a4d6ce`). Beta3's `down` J50 was later re-measured at **40.8** against
WBIC's **93.0** under the fixed physics step -- the failure that motivated
Gamma1: Beta3 rode at 0.274 m against its commanded 0.320 m, with no way to
perceive or correct it.

**Root cause, fixed in Gamma1:** the reward priced a height deficit too
cheaply, the observation had no `z`, and no action reached the height
command. Full design/measurement writeup: `docs/gamma1_plan.md`.

**These checkpoints can no longer be evaluated live.** Gamma1 changed the
shared observation/action dims (46->54, 24->25) for the whole envpool build, so
`VecNormalize.load()` now throws a shape-mismatch loading any pre-Gamma
checkpoint (Beta, Beta2, Beta3, X, Y, Z, Z2). Only WBIC and Gamma-generation-
or-later RL models can go in the same live sweep; treat pre-Gamma J50 numbers
above as historical record, not reproducible today.

## The Gamma line

All four inherit `envpool.toml` directly (not the Beta chain -- see
`config/robots/sim/envpool_train_Gamma1.toml`'s own header for why), so every
training delta is stated explicitly in each overlay rather than inherited
silently.

| | Gamma1 | Gamma2 | Gamma3 | Gamma4 |
|---|---|---|---|---|
| Steps | 40M | 40M | 40M | 40M (continuation of Gamma3) |
| LR | adaptive, desired_kl=0.01, LR_MAX=1e-4 -> ratcheted to ceiling and stuck | adaptive, LR_MAX=1e-5, desired_kl=0.001 (falls) -> settled ~4.4e-6 | fixed 1e-5, no adaptive | adaptive, desired_kl=0.01, LR_MAX=5e-05 (restores Gamma1 run 2's proven-stable setting) |
| Disturbance | [200,200,200] N, 0.2s/0.8s pulse | same as Gamma1 | Beta1's nominal [40,40,70] N | [500,500,500] N (100 N.s/axis), 0.2s/0.3s pulse (more frequent) |
| Warm start | scratch | scratch | scratch | copy of Gamma3's final weights |
| Why | first fix for the down-axis defect | test whether LR can be made to anneal down instead of ratchet up | isolate Beta1's disturbance magnitude on the Gamma1 recipe | push disturbance much harder; fix Gamma3's stuck `explained_variance` |

**Gamma1 run 1 vs run 2:** run 1 used `LR_MAX=1e-4`; `approx_kl` never
exceeded 0.007 at any tested rate, so the adaptive controller's increase
branch fired continuously with nothing to stop it, climbing past the level
that was actually stable (5.06e-05) to 7.59e-05, where `ep_rew_mean` dipped.
Run 2 (the one reported below) capped `LR_MAX` at 5e-05 and held stable for
the rest of training. `data/gamma1_run1_lr_too_high/` in the envpool repo is
kept for reference.

**Gamma3's `explained_variance` never cleared ~0.4** across its full 40M
steps (fixed 1e-5 LR likely starved the critic). Gamma4 restored the
adaptive mechanism at Gamma1 run 2's exact proven-stable setting specifically
to fix this -- `explained_variance` climbed to a sustained 0.80-0.92 instead.
`ep_rew_mean`/`ep_len_mean` trended down over Gamma4's run, but this may just
reflect the much harder task (500 N ceiling, more frequent pulses) rather
than a real regression -- **training curves are not a reliable quality
signal in this environment** (see below); it needs a J50 checkpoint probe to
know.

### J50 results

Down axis, standardized 10-110 N.s grid (`evaluations/j50.py`):

| Controller | Down J50 (N.s) |
|---|---|
| WBIC | 93.0 [87.0, 99.0] |
| Beta3 (historical, can't re-run) | 40.8 |
| Gamma1 (40M, final) | 67.0 |
| Gamma3 (30M checkpoint) | (90, 100] -- see caveat below |
| Gamma3 (40M, final) | 83.1 [81.0, 84.7] (refit, see below) |

Full 6-direction fine-cliff sweep, Gamma3's **40M/final** checkpoint vs WBIC
(`evaluations/results/20260907_gamma3_40M_finecliffs`):

| Direction | WBIC J50 (N.s) | Gamma3-40M J50 (N.s) |
|---|---|---|
| fwd | 45.9 [44.3, 47.5] | 47.5 [46.1, 48.9] |
| back | 69.0 [66.6, 71.4] | 53.1 [49.7, 56.4] (refit) |
| left | 22.4 [12.7, 26.6] | 16.5 [4.5, 22.8] (wide CI) |
| right | 22.6 [18.1, 25.6] | 30.8 [28.6, 32.7] |
| up | 40.6 [38.6, 42.9] | 42.0 [40.5, 43.4] |
| down | 92.3 [90.3, 94.2] (refit) | 83.1 [81.0, 84.7] (refit) |

Gamma3 ties or beats WBIC on 3/6 axes (fwd, up, right); trails on back/left/
down. Still, `down` at 83.1 is far above Beta3's 40.8 and above Gamma1's
67.0.

**Open finding, not yet explained:** Gamma3's `down` J50 measured on the 30M
checkpoint looked like it could be >=90 (5/5 survival at 90 N.s in a coarse
5-run/cell probe); the fine sweep on the **final 40M** checkpoint found only
2/25 (8%) survival at that same 90 N.s, and a refit J50 of 83.1. The last 10M
steps of training may have regressed this axis. Not investigated further --
whoever picks this up next should check whether it's real (compare more
checkpoints along the way) or a training-seed/eval-noise artifact.

Gamma4's 6-direction J50 sweep was in progress when this doc was last
updated -- check `evaluations/results/20260907_gamma4_broad` and any
follow-on fine-cliff run-dir for the finished table.

## A fitting-tool bug found while measuring the above

`evaluations/j50.py`'s Newton-Raphson logistic fit (`fit_logistic`) starts
from a fixed initial guess (`a=4.0, b=-0.2`, implicitly assuming J50~20 N.s).
That's fine when the tested impulse grid spans low-to-high values, but a
grid that only covers a narrow, high-value window (e.g. `down`'s fine-cliff
grid of [80,85,90,95,100,105], with no low anchor point) is badly mismatched
against that fixed starting point, and the fit can diverge to a nonsensical
positive slope instead of converging -- reported as "unresolved" on data that
is actually clean and monotonic. Worked around this session by refitting
those cells directly with a data-driven initial guess (computed from the two
extreme rungs' own logits: see the refit numbers above, marked "(refit)").
**Not fixed in `j50.py` itself yet** -- the fixed initial guess is a latent
bug that will hit any future narrow high-impulse grid the same way. Fix:
make the initial guess data-driven (e.g. the same logit-interpolation used
for the manual refit) instead of a hardcoded constant.

## Training curves are not a reliable convergence/quality signal here

Established this session, worth restating for whoever trains the next line:
`ep_rew_mean`, `ep_len_mean`, `explained_variance`, and even `approx_kl`/
`adaptive_lr` all describe optimizer-side behavior, not push-recovery
quality. Gamma1's `ep_rew_mean` was flat and noisy for its *entire* 40M-step
run while `down`-axis J50 improved from 40.8 to 67.0 underneath it. The only
trustworthy way to know if a checkpoint is actually better is a J50 (or
equivalent task-specific) probe at that checkpoint, not reading the training
curve. If you want a convergence curve, probe several checkpoints along a
run and plot J50 (or survival at a fixed impulse) vs. training step --
nobody has done this yet for any Gamma line.

Also worth knowing: training episodes are **capped at 1000 steps = 10.0 s**,
and there are two separate reasons these curves mislead.

**The 1000-step cap** (corrected 2026-09-07; this section previously claimed
there was no timeout at all). `humanoid.h`'s `DefaultConfig()` indeed never
rebinds `max_episode_steps`, but the value does not fall through to envpool
core's `std::numeric_limits<int>::max()`: the per-env registration binds it.
`envpool/mujoco/gym/registration.py` lists `("Humanoid", "v4", True, 1000)`
and passes that fourth field to `register(...)`, and `humanoid.h`'s step
function enforces it as `hit_timeout = (elapsed_step_ >= max_episode_steps_)`.
At the 100 Hz policy rate (`controller_dt = 0.002`, decimation 5) that is a
10.0 s episode -- shorter than the eval harness's own ~15.5 s window.
Measured confirmation: alpha and Gamma3 both peak at `ep_len_mean` of exactly
1000. **Gamma3 sat pinned at the cap for its whole run**, so its flat curve
carries no information about the policy at all -- there was no headroom left
to show.

**`ep_rew_mean` is normalised, not raw.** `VecMonitor` wraps *outside*
`VecNormalize(norm_reward=True, clip_reward=10.0)` (see the "BEFORE
VecMonitor" comment at `envpool/examples/train.py`), so the logged reward is
divided by a running return-std that grows as the policy improves --
self-cancelling by construction. Empirically it is just episode length
rescaled: `ep_rew_mean / ep_len_mean` is near-constant within every run
(0.035-0.055, sd 0.0006-0.005), with corr(rew, len) up to 0.994. This is also
why training reward (~20-50) and `eval_rl.py` reward (~1302) disagree so
wildly.

Together: `ep_len_mean` measures time-to-fall on a bounded [0, 1000] scale,
and where a run sits on that scale is set by its **force config**, not its
skill -- Gamma3 ([40,40,70] N) pinned at 1000, Gamma1/2 ([200,200,200]) ~500,
Gamma5 ([100,100,100]) 800-900, Gamma4 ([500,500,500], pulses every 0.5 s)
max 404 and falling. Comparing these curves across runs compares force
ceilings. Alpha's much-remarked early rise (`ep_len` 211 -> 812) was the climb
off the floor toward the cap and was over by 0.8M steps -- 4% of its run;
the remaining 19M steps were flat, then declining.

Two fixes worth making, neither done: move `VecMonitor` INSIDE `VecNormalize`
so `ep_rew_mean` reports raw reward, and reconcile the 10.0 s training cap
with the 15.5 s eval window (deferred before to keep force-ceiling and
episode-length changes from confounding the same experiment).

## Parked

- **Per-axis curriculum.** One scalar drives all three axes in
  `MdlSimDriver`, so any curriculum pins *total* difficulty and every axis
  gain is paid for by another. Gamma1-4 keep the curriculum off entirely
  rather than work around this; lifting it needs three independent scales
  (a code change).
- **`docs/modularity_interface_plan.md`** -- unimplemented, still open.
- **The `j50.py` fixed-initial-guess bug** above -- needs a real fix, not
  just the manual workaround used this session.
- **The Gamma3 30M-vs-40M `down`-axis regression** above -- needs
  investigation, not yet started.

## Gotchas

- **Re-measure the gait period for every retrained policy.** The harness
  takes the left/right mirror offset as `T/2`; a stale value compares
  mismatched gait phases and invents a directional effect.
  `evaluations/core/controllers.py`'s `GAIT_PERIOD_*` constants are the
  source of truth; re-measure with a single no-force episode and a
  contact-rising-edge regression whenever a model retrains.
- **The curriculum scale resets every time training starts** (when a
  curriculum IS enabled -- Gamma1-4 keep it off). It persists across episode
  resets but not across processes, so each stage re-climbs from
  `external_force_curriculum_start`.
- **Evaluating a pre-Gamma checkpoint against the current envpool build
  will crash**, not silently misbehave -- see "These checkpoints can no
  longer be evaluated live" above.
- **Rendering** needs `-DMUJOCO_ENABLE_OSMESA=ON`. X11/GLFW fails in the
  container (`BadAccess` on `X_GLXMakeCurrent`); output is fragmented MP4 --
  remux with `ffmpeg -c copy -movflags +faststart` before it will play.
