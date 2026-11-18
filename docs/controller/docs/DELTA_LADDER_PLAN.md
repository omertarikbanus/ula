> Commands in this document use the pre-monorepo layout (envpool/quadcontrol repos); see the root README.md for the current workflow.

# Plan: putting Delta on the shared impulse ladder

> **Superseded development plan. Do not use this as the paper protocol.** Delta
> is development history, and the force-impulse ladder described here has been
> replaced by a common fixed velocity-change ladder for Kim, Rudin, and the
> proposed controller. See `docs/controller/docs/ICRA_PAPER_REFERENCE.md`.

**Status:** proposed, not started. Nothing here has been run.
**Written:** 2026-09-10, after merging `delta-privileged-critic`.

## Why

Delta's existing numbers and the ICRA record's numbers are not comparable:

| | ICRA record (gamma5, gamma7, WBIC) | Delta as measured |
|---|---|---|
| impulse sampling | 7-rung ladder per direction | one test impulse per direction |
| episodes/cell | 128 | 64 |
| basis | shared ladder, paired per episode | survival vs. a stored WBIC threshold |

One impulse per direction yields no survival curve, therefore no J50, therefore
no bootstrap CI and no way to see the curve-*shape* effect that the study's most
important claim (S3) rests on. "Delta wins 5/6" and "gamma5 improves in 3 of 6"
are answers to different questions and must not share a table.

This plan measures Delta on exactly the ladder the record already uses.

## The key economy

**WBIC, gamma5 and gamma7 do not need re-running.** They are already measured on
this ladder at n=128, and claim S6 established that the pipeline is
bit-for-bit deterministic — 1920 episodes reproduced episode-for-episode.

That turns a 14.1 h job into a ~1 h job, but it is conditional on one thing:
that the merged 61-dim build is dynamically identical to the 54-dim build the
existing numbers were measured on. Phase 2 tests that rather than assuming it.

The static argument that it *should* hold: the merge's C++ additions
(`MdlSimDriver::footContactState`, `simHWGetFootContactState`,
`RLPipelineRuntime::footContactState`) are `const` read-only accessors over
`_data->contact`. They mutate no simulator state and are called only while
filling the observation. The observation change appends seven values at indices
54-60 and leaves 0-53 byte-identical in layout and order.

## What must change in the code

### M1 — a generic candidate flag for `sweep`

`sweep` resolves controllers through `core/controllers.py:resolve_controllers`,
which hard-codes nine keys (`B,X,Y,Z,Z2,Beta,Beta2,Beta3,Gamma1`) each with its
own `--rl-model-<KEY>` argument. Adding a tenth bespoke key for Delta continues
a pattern that is already the wrong shape.

`checkpoint_screen.py:58` shows the better path already exists:

```python
runner.run_cell("X", spec, args.runs, args.run_dir, tag, model_path=model, ...)
```

`run_cell` takes an arbitrary tag and model path; only the CLI is restrictive.

**Change:** add `--candidate NAME=/app/path/model.zip` (repeatable) to
`evaluations/tests/sweep.py`, mirroring `checkpoint_screen`'s flag. Each becomes
a `Controller(NAME, "rl", f"rl_{NAME}", NAME, path)` appended after whatever
`--controllers` resolved. No change to `resolve_controllers` itself.

**Test:** `--candidate delta=...` writes to `rl_delta/` and its `cell_meta.json`
carries the right `controller_artifact` sha256.

### M2 — observation-width compatibility

The env now emits 61. `examples/common/evaluation.py:load_model_and_normalization`
does `VecNormalize.load(file, env)` then `PPO.load`. For Delta (61-dim
normaliser, `AsymmetricActorCriticPolicy` with `actor_obs_dim=54`) that is
already correct. For gamma5/gamma7 (54-dim normaliser, `MlpPolicy`) both calls
fail on shape.

Phase 2 needs those two to run, so this must be fixed.

**Change:** auto-detect, no flag. Load the model with `env=None`, read
`model.observation_space.shape[0]`, and if it is smaller than the env's,
interpose a `VecEnvWrapper` that slices `obs[..., :n]` *before* `VecNormalize`
is applied — so the normaliser sees the width its statistics were fitted on.
Then `model.set_env(...)`.

Auto-detection is preferred over a flag because a wrong flag value fails
silently into wrong actions, whereas a mismatch detected from the checkpoint
itself cannot be set wrong.

**Do not** try to reload gamma5/gamma7 through `AsymmetricActorCriticPolicy`.
They were saved as `MlpPolicy`; the policy class is part of the checkpoint.

### M3 — record the observation width in provenance

`cell_meta.json` records `scoring_version`, `force_frame`, `randomize_init` and
the model hashes, but not the environment's observation width. That is exactly
the axis that just changed under us, and it was invisible.

**Change:** add `observation_dim` (and, if cheap, the envpool commit) to the
provenance dict at `core/runner.py:349`. Then any future comparability question
is answerable from the data rather than from git archaeology.

## Phases

### Phase 0 — rebuild and verify (no measurement)

1. `make docker-run`, then `make run` inside the container. *(Project rule: never
   hand-write `docker run`, never pip-install envpool piecemeal.)*
2. Confirm the width:
   ```
   python -c "import envpool; e=envpool.make('QuadrupedWBC-v1','gym',num_envs=1); print(e.observation_space.shape)"
   ```
   Expect `(61,)`. If it prints `(54,)` the rebuild did not take.
3. Re-assert actor invariance (Delta's authors report this; make it a gate):
   perturb observation indices 54-60 only, confirm the actor distribution is
   bit-identical and the critic value changes.

**Gate G1:** width is 61 and the actor ignores 54-60.

### Phase 1 — implement M1, M2, M3

No simulation. Unit-level checks only:
- a 54-dim checkpoint loads against the 61-dim env and produces finite actions;
- a 61-dim checkpoint (Delta) loads unchanged, no slice applied;
- `--candidate` writes the expected tag and hashes.

### Phase 2 — the replication gate ⚠ the load-bearing step

Re-run **gamma5@4M** on the new build, on two directions of the existing ladder
(14 cells, n=128, same seed 42, same `--no-randomize-init`), into a *separate*
run directory so nothing existing is overwritten.

Choose `left` and `fwd`: left is the largest measured effect, fwd is where the
curve shape matters and where survival is partial at most rungs — partial cells
discriminate far better than 0/128 or 128/128 cells, which would reproduce
trivially.

Compare **per-episode outcome vectors**, not survival rates, against
`icra_record/data/raw/j50_ladder/rl_X/`. `scripts/lr_analyze.py` already does
exactly this comparison and can be reused.

**Gate G2:** all 14 cells reproduce episode-for-episode.

- **Pass** → the two builds are dynamically equivalent *and* the M2 slice is
  correct. The existing WBIC/gamma5/gamma7 numbers stand, and Delta can be
  measured against them. Proceed.
- **Fail** → stop and diagnose before measuring anything. Do not proceed to
  Phase 3; a Delta result measured against numbers from a different build would
  be exactly the error this plan exists to avoid. See Contingency.

### Phase 3 — Delta on the full ladder

```
python3 evaluations/run.py sweep \
  --candidate delta=/app/envpool/data/delta_best/quadruped_ppo_model.zip \
  --controllers "" --runs 128 --seed 42 --no-randomize-init \
  --impulses <per-direction> --dirs <one direction at a time> \
  --run-dir 20260911_delta_ladder --skip-existing \
  --survival-only --trace-runs 0
```

Same ladder as the record, direction-major so each direction is analysable as
it lands:

| direction | rungs (N·s) |
|---|---|
| left | 10, 16, 22, 28, 34, 40, 46 |
| right | 12, 18, 24, 30, 36, 42, 48 |
| down | 70, 80, 88, 96, 104, 112, 122 |
| up | 30, 35, 39, 43, 47, 52, 58 |
| fwd | 30, 38, 44, 47, 51, 57, 64 |
| back | 45, 55, 62, 66, 71, 78, 88 |

Protocol axes must match the record exactly: `seed=42`,
`randomize_init=false`, `force_frame=body_latched_at_onset`, `onset_cycle=3`,
`scoring_version=phase_window_v2`, `survival_only=true`,
`terminate_when_unhealthy` left at its default, commanded speed unchanged.

**Gate G3:** the no-force control cell survives 128/128. `sweep` runs one per
invocation by default; do not pass `--no-noforce`.
**Gate G4:** the force audit reports exact delivery at every rung — the runner
enforces this already.

**Model:** `delta_best` (26,000,384 steps; sha256 `1c2c9823a5…`) is the
selected checkpoint and the only one that needs to be on the ladder. Running
`delta_20M` as well would show what the refinement bought, at +40 min; optional.

### Phase 4 — lateral shared ladder (optional, recommended)

The record's `lr_symmetry` result found gamma5 and gamma7 have *opposite*
significant lateral asymmetries. Delta is a third draw on that question, and
it is 10 minutes.

Ladder `18, 24, 30, 36, 42` for both left and right, seed 42 — matching
`scripts/lr_sym.py` so the McNemar pairing works.

### Phase 5 — analysis and record update

- Extend `scripts/gen_results.py` to a fourth controller: survival cells, J50
  with 4000-replicate bootstrap CI (seed 7), Wilson intervals.
- McNemar (`binomtest` on discordant pairs) Delta vs WBIC and Delta vs gamma5 —
  valid because all cells share one onset schedule.
- Fisher tail tests wherever WBIC is ≤10%, the S3 comparison.
- Re-render `03_results/j50_ladder/plots/survival_curves.*` with four series.
- New `03_results/delta_ladder/README.md`; update `04_findings/claims.md`
  (S1–S6 may all need a Delta column) and `MANIFEST.json`.
- Rewrite the "not comparable" section of `02_protocol/comparability.md` — it
  becomes a historical note once this lands.

## Run-time estimate

Measured from the principal ladder's own cell completion timestamps
(`evaluations/results/20260909_j50_ladder`, n=78 consecutive RL gaps, n=43 WBIC):

| cell type | median | p10–p90 |
|---|---|---|
| RL, 128 eps, `--survival-only`, vectorised | **56 s** | 54–57 s |
| WBIC, 128 eps, serial, fresh process/episode | **1105 s** (18.4 min) | 940–1634 s |

RL cells are grouped by controller, not interleaved, so 56 s is one whole cell.

| phase | cells | estimate |
|---|---|---|
| 0 — rebuild + verify | — | build time unmeasured; budget it, don't trust a guess |
| 1 — code changes | — | no simulation |
| 2 — replication gate | 14 | **13 min** |
| 3 — Delta full ladder | 42 + 6 no-force | **45 min** |
| 4 — lateral ladder (optional) | 10 | **10 min** |
| 5 — analysis | — | minutes |
| | | **≈ 1 h 10 min of simulation** |

Against 14.1 h for the original ladder. The entire saving is WBIC: 42 baseline
cells at 18.4 min each is 12.9 h on its own, and determinism makes it
unnecessary.

Add ~40 min per additional Delta checkpoint.

## Contingency — if Gate G2 fails

If gamma5 does not reproduce on the new build, the builds differ in some way not
accounted for, and every cross-build comparison is void. The honest response is
to re-measure all four controllers on the 61-dim build:

| | cells | time |
|---|---|---|
| WBIC | 42 | 12.9 h |
| gamma5, gamma7, Delta | 126 | 2.0 h |
| | | **≈ 15 h** |

That is the real cost of the merge if the assumption fails, and it is the reason
Phase 2 comes before Phase 3 rather than after.

## Two things not to conclude

**Delta's privileged critic is not test-time cheating.** The privileged values
feed the critic during training only; at evaluation the critic is not run and
the actor sees the same 54 observations gamma5 and gamma7 see. Delta is a fair
entrant on this ladder. A reviewer may raise this; the answer is that the
asymmetry is a variance-reduction device, standard in sim-to-real work.

**One seed is still one seed.** Delta is a single training run, as gamma5 and
gamma7 each are. Limitation L7 applies to it identically, and the record's
finding that two policies had *opposite* lateral asymmetries is the reason to
state it rather than hope no one asks.
