# Force curriculum scale silently attenuates training disturbances

> **Historical defect record.** This explains reproducibility of earlier
> Gamma/Beta development runs; it does not define the current paper recipe. See
> `docs/controller/docs/ICRA_PAPER_REFERENCE.md` for the selected method.

**Status:** Defect A **FIXED 2026-09-05**, committed in `b618e15`
("Add Gamma1: height-residual action + reweighted down-axis reward"), as a
precondition for Gamma1 training with the curriculum off. The multiply is now
guarded: `const mjtNum scale = _curriculum_enable ? _curriculum_scale : 1.0;`.
Candidate fix 2 (below) is the one applied; 1 and 3 were not.

**Reproducibility consequence:** re-running `envpool_train_Beta1.toml` after this
fix no longer reproduces Beta1. Beta1's effective exposure was
`[40, 40, 70] x 0.3 = [12, 12, 21] N`; to reproduce it, state that product as
`external_force_max` directly. Beta2/Beta3 are unaffected -- they enable the
curriculum, so the scale applied either way. Already-reported Beta results are
unchanged; only re-runs are.
**Found:** 2026-08-24, while asking whether Beta trained with a 0.3 curriculum gain.
**Affects:** RL training only. Evaluation/sweep numbers are unaffected (see below).

## Summary

Beta (`envpool_train_Beta1.toml`, 35.1 M steps) trained against external forces
**3.3x weaker than its config states**: an effective `[12, 12, 21] N` instead of
the configured `external_force_max = [40, 40, 70]`.

Two independent defects combine to produce this. Neither is visible from the
training config alone.

## Defect A — `_curriculum_scale` is applied without checking `_curriculum_enable`

`src/hardware/mujocohw/MdlSimDriver.cc:1641`, in the `random`-mode pulse branch:

```cpp
mjtNum max_abs = std::abs(_external_force_max[i]) * _curriculum_scale;
```

There is no `_curriculum_enable` guard on this multiply. Meanwhile
`_updateForceCurriculum()` (line 1382) early-returns when the curriculum is
disabled:

```cpp
if (!_curriculum_enable || !_curriculum_pending || !_data) { return; }
```

So with the curriculum **off**, `_curriculum_scale` is never updated but is
still applied. It stays pinned at whatever `external_force_curriculum_start`
set — `0.3` for Beta (`envpool_train_Beta1.toml:31`), which is also the header
default (`MdlSimDriver.hh:276`).

**Disabling the curriculum does not disable the scale; it freezes it at
`curriculum_start`.** A config that reads "curriculum off" therefore still runs
at 30% force. This is the trap: `external_force_curriculum_enable = false`
reads as "no curriculum effect" and means the opposite.

## Defect B — `envpool_train_Beta1.toml` documents a code path it does not take

Z2 line 5 is `%include envpool.toml`, which sets
(`envpool.toml:53-54`):

```toml
external_force_on_duration  = 0.2
external_force_off_duration = 0.2
```

Z2 discusses these keys only in a comment and never unsets them, but its
comment asserts the opposite of what runs:

> Continuous forcing, not a pulse train: each axis is resampled i.i.d.
> U(-max, +max) every external_force_interval and never released. [...]
> Leaving the durations unset keeps the legacy path so existing configs are
> unaffected.

The durations are **inherited, not unset**. The branch condition at
`MdlSimDriver.cc:1628` is `on_duration > 0.0 && off_duration > 0.0`, so Beta
took the **pulse-train** path, not the continuous one. That matters twice
over: it is the wrong disturbance structure per the config's own reasoning,
and — unlike the continuous branch at line 1659, which uses a bare
`std::abs(_external_force_max[i])` with no scaling — the pulse branch is the
one carrying Defect A.

Had the durations genuinely been unset, the continuous branch would have run at
full magnitude and Defect A would never have fired.

## Effective training distribution for Beta

| axis | configured max | effective max (x0.3) | typical \|F\| (U(-m,m)) | pulse impulse @0.2 s |
|---|---|---|---|---|
| x (fore-aft) | 40 N | 12 N | ~6 N | ~1.2 N.s |
| y (lateral)  | 40 N | 12 N | ~6 N | ~1.2 N.s |
| z (vertical) | 70 N | 21 N | ~10 N | ~2.1 N.s |

The evaluation sweep tests 10-80 N.s. Beta was trained on pulses roughly an
order of magnitude smaller than the weakest cell it is scored on.

Note the 1.75x vertical bias in `external_force_max` survives the scaling
([12, 12, 21] holds the same ratio), so both effects are real: a uniform 3.3x
attenuation *and* an axis imbalance. The attenuation is much the larger.

## Evaluation is NOT affected

The sweep drives `external_force_mode = "fixed"`, which takes a different
branch (`MdlSimDriver.cc:1613`) and applies the commanded vector directly:

```cpp
_external_force_current[i] = force_on ? _external_force[i] : 0.0;
```

No `_curriculum_scale` appears on this path. Measured J50 values and survival
matrices are therefore valid as reported.

## Consequence

Beta's off-axis fragility (lateral J50 < 20 N.s) is explained by an
under-scaled training distribution, not by a limitation of RL-over-WBIC. It is
a config/plumbing defect, and the corresponding retrain is a fair experiment
rather than a rescue.

## Candidate fixes (2 applied 2026-09-05, see Status above)

1. **Config-only, no code change:** set
   `external_force_curriculum_start = 1.0` in the training TOML. This makes the
   unguarded multiply a no-op and yields exactly `external_force_max`. Lowest
   risk; does not disturb any other config.
2. **Code:** guard the multiply, e.g. use `1.0` when `!_curriculum_enable`.
   Correct, but it silently changes training-force magnitudes for every
   existing config that uses `random` mode with both durations set, so it must
   not land quietly.
3. **Config:** explicitly set the durations to `0.0` in the training TOML to
   actually take the continuous branch the Z2 comment describes. Changes the
   disturbance structure as well as its magnitude — two variables at once.

Whichever is chosen, the Z2 comment block needs correcting: it currently
misdescribes both the magnitude and the structure of the forcing that ran.

## Related: the WBIC baseline was separately broken (now fixed)

Measured 2026-08-24 (`results/20260824-205844_parity_both`, 10 eps/cell): the
WBIC+MPC baseline survived only **10% of undisturbed runs (1/10)**, so every
disturbed WBIC cell in that sweep sat at the noise floor and no B-vs-Beta
comparison could be drawn from it. This was an independent problem from the
curriculum defect above -- root cause was the 2 ms physics integration step
(`docs/controller/docs/archive/gamma-line-record.md`'s Phase 1). Decoupling the control period from the
MuJoCo timestep (500 Hz control, 1 ms physics) fixed it to 10/10; see
`test_model_declares_its_timestep` / `test_both_pipelines_take_the_control_period_from_config`
in `evaluations/tests/test_parameter_parity.py`, which now pin this so it
cannot regress silently.
