# Which runs may be compared with which

The single largest source of error in this study has been comparing cells
measured under different protocols. This page exists so a downstream reader
does not repeat it.

## The protocol axes

Two cells are comparable only if **all** of these match:

| axis | principal ladder value | why it matters |
|---|---|---|
| `randomize_init` | **False** (nominal init) | changed the baseline's lateral J50 from 17.4 to 24.5 N·s |
| `force_frame` | `body_latched_at_onset` | a world-frame push lands at a different body angle each episode |
| `onset_cycle` | 3 | |
| `scoring_version` | `phase_window_v2` | |
| `survival_only` | varies by controller, see below | |
| commanded speed | 0.8 m/s base | |
| `force_seed_base` / seed | 42 | fixes the shared onset schedule |
| episodes per cell | 128 | 32-episode cells are not interchangeable |
| `terminate_when_unhealthy` | True (except failure-shape) | |

These are recorded in each cell's provenance by `core/runner.py:349`.

## The initialisation trap — a worked example

The preserved baseline at `analysis/baselines/wbic_20260907/j50.csv` was
measured with `randomize_init = True`. The principal ladder uses nominal init.
For four directions this makes little difference; **for the lateral axis it
makes a large one**:

| direction | preserved (randomised init) | matched (nominal init, n=128) |
|---|---|---|
| left | 17.43 | **24.5** |
| right | 20.30 | 21.4 |
| up | 40.85 | 39.9 |
| down | 88.30 | 91.5 |
| fwd | 47.46 | 46.4 |
| back | 62.61 | 66.5 |

Left moves by 41%; nothing else moves by more than 6%. An early version of
this record claimed a 2.16× lateral improvement by dividing a nominal-init
policy J50 by a randomised-init baseline J50. **The correct matched figure is
1.55×.** This is recorded as a superseded claim in `deprecated/README.md`.

Lesson for the reader: the preserved baseline is protocol-robust on five of
six axes and it is tempting to treat it as robust everywhere. It is not.

## `survival_only` and why it is not a confound

The RL cells are run with `--survival-only`, which scores survival and skips
the tracking, torque and effort metric families. The baseline cells are not.
This changes **which columns are written**, not how survival is computed —
`metrics.py` applies the identical rule in both cases. Survival numbers are
therefore comparable; the tracking and effort columns exist for the baseline
only and no cross-controller claim is made from them.

The reason for the asymmetry is throughput: RL cells run vectorised at 32
environments (~19 s per 32-episode cell) while the baseline runs strictly
serially (~270 s per 32-episode cell). The baseline dominates wall clock by
roughly 14×.

## `terminate_when_unhealthy` — a real asymmetry

Under EnvPool the RL episode **ends the instant z leaves the band**. The
native baseline log always runs the full window. For scoring this is
harmless — a one-strike rule gives the same verdict either way — but it means
the two controllers' logs are **not** comparable in shape after the first
boundary crossing.

This blocks any claim about *how* a controller fails unless the flag is
overridden. `--run-past-unhealthy` exists for this and was used for
`03_results/failure_shape/`. Any future failure-mode comparison must use it.

## The mirror-symmetry check was never run

`core/results.py:332` defines `mirror_pair_report`, whose purpose is verifying
that a left/right pair is a true mirror counterfactual. **It is never called
anywhere in the codebase.** Its docstring references
`forces.MIRROR_ONSET_SHIFT`, and that constant **does not exist** in
`forces.py` — it was documented but never implemented. Its default
`half_period = 0.270` also disagrees with the actual 0.2 s gait half-period
(`00_system/platform.md`).

In this study that turns out to be harmless. The docstring's concern — that a
trot maps onto itself only under a mirror *combined with* a half-period shift,
so a left and a right push at the same instant differ in phase — applies to
**fixed-phase** pushes. These pushes are phase-swept across the full gait
cycle and left/right cells share an identical onset schedule, so the phase
difference averages out and the pair is directly comparable.

Recorded because the verification itself was never performed, and a reader
should know that rather than infer it from the presence of the function.

## The Delta line — superseded 2026-09-10, read this in full

On 2026-09-10 the `delta-privileged-critic` branch was merged into
`docs/controller-parity`, the branch carrying this record. It adds a third
controller line — **Delta**, an asymmetric actor-critic whose critic sees seven
privileged simulator-truth values (applied world force ×3, MuJoCo foot contacts
×4) that are sliced away before the actor. Its results live in
`evaluations/analysis/delta_20M_evaluation.md`,
`delta2_20M_evaluation.md` and `delta_optimization_20260910.md`, with run data
under `evaluations/results/20260910_delta_*`.

**As of 2026-09-10 this is only half true, and the distinction matters.**
Delta has since been re-measured on the identical shared ladder at n=128
(`../03_results/delta_ladder/`), and *those* numbers are fully comparable —
same rungs, same seed, same onset schedule, same simulator binary, paired
episode-for-episode. Use them.

What follows applies to Delta's **original screening numbers**, which are still
present in `evaluations/analysis/delta_20M_evaluation.md`,
`delta2_20M_evaluation.md` and `delta_optimization_20260910.md`. Those remain
non-comparable and must not be quoted beside anything in this record:

| axis | this record | Delta |
|---|---|---|
| impulse sampling | 7-rung ladder per direction | one test impulse per direction |
| episodes per cell | 128 | 64 |
| comparison basis | shared ladder, paired per episode | survival vs. a WBIC threshold |

A single impulse per direction cannot produce a survival curve, so it cannot
produce a J50, and it cannot show the curve-flattening effect that claim S3
turns on. Delta's "5/6 wins" and this record's "improves in 3 of 6 directions"
are not two answers to one question; they are answers to different questions.

That re-run has been done — `../scripts/delta_ladder.py`, 2026-09-10, 37.9 min.
Quote `../03_results/delta_ladder/` and claim S8. Quoting the screening numbers
beside the ladder numbers would still be exactly the error
`../04_findings/claims.md` was written to prevent.

Delta's selected checkpoint is `envpool/data/delta_best/quadruped_ppo_model.zip`,
sha256 `1c2c9823a566884250305938ca2088fe98804ab08999674e79cb51d51fcd205a`.

## The Rudin arm — comparable in protocol, not in plant

Added 2026-09-11. An end-to-end RL policy (`unitree_rl_gym`'s Go2 recipe, exactly
reproduced) measured on the identical ladder: same rungs, seed 42, nominal init,
onset schedule and z-band scoring, so its cells pair episode-for-episode with the
principal run and McNemar applies. Results in `../03_results/rudin_ladder/`.

Every axis in the table at the top of this page matches. **Two things outside
that table do not**, and both must be declared:

| axis | Kim / Ours | Rudin | consequence |
|---|---|---|---|
| calf torque limit | 45.43 N·m | **35.55 N·m** | a different robot, not a different controller |
| `terminate_when_unhealthy` at eval | `True` | **`False`** (hardcoded, `_rl_eval.py:202`) | no z-band verdict changes; log shapes differ |

The torque limit is the one that matters. `quadruped_pd.h:380` overwrites
MuJoCo's actuator force range with the Go2 URDF efforts in that environment
only, so this arm runs a 22% weaker knee than the two it is compared against.
That is faithful to the recipe and unfaithful to the comparison. It is the
reason no causal method-versus-method claim is licensed forward or downward —
see `../04_findings/limitations.md`, L12, and the re-run that would settle it.

The termination difference is harmless for scoring (one-strike, limitation L5)
but means this arm's `cell_meta.json` records `run_past_unhealthy: false` while
its environment in fact ran with termination disabled.

**Training-side differences are expected and are not confounds to be fixed.**
This arm is a *different method*, so 50 Hz control, observation noise,
`push_robots`, friction randomisation and flat terrain are properties of the
baseline being compared, not protocol errors. They belong in the paper's
description of the baseline (`../01_training/rudin_recipe.md`), not in this
page's comparability table. The distinction to hold onto: differences in *how an
arm was trained* are part of what is being compared; differences in *the robot it
runs on* or *how it is scored* are not.

## Plant changes for the v1 re-run (2026-09-12)

The table above describes the archival single-seed results. Three plant-level
items changed for the `rerun_protocol_v1` re-run, and every arm is retrained and
re-evaluated against them:

| axis | archival | v1 | note |
|---|---|---|---|
| calf torque limit | 45.43 / **35.55** N·m | 45.43 N·m for all arms | the PD task's runtime override was deleted; the MJCF's `forcerange` is now the only source |
| ground friction | 0.6 | **1.0** | matches the ground plane the Rudin recipe randomises against, so its training range now contains the evaluation value |
| controller `contact_mu` | 0.45 | **0.75** | unchanged 75 % margin against the new plant friction; preserves the baseline's design conservatism rather than silently tightening it |

Friction randomisation is now available to **both** learned arms through one
shared implementation (`quadruped_domain_rand.h`), rather than existing only in
the Rudin task. It is off by default and off at evaluation for both.

The remaining training-side differences stand as the section above frames them —
properties of the methods being compared, not protocol errors. The largest is
control rate: **Ours runs its policy at 100 Hz** (`controller_dt` 0.002 x
`frame_skip` 5) against **Rudin's 50 Hz**. That is a disturbance-rejection
bandwidth advantage and must be stated wherever the comparison is claimed; it is
structural, since the WBC stack requires its rate and 50 Hz is the source recipe.
