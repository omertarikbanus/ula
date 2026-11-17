# Beta parity re-validation

Date: 2026-08-23
Branch: `docs/controller-parity`
Spec: `docs/superpowers/specs/2026-08-18-controller-parity-design.md`
Plan: `docs/superpowers/plans/2026-08-18-controller-parity.md` (Task 9)

Status: **partial.** Beta is trained and characterised. The B-vs-Beta comparison
the plan asks for has NOT been run, because the WBIC baseline does not survive
the agreed environment — see "Blocking finding" below.

---

## 1. Blocking finding: the baseline falls at a 2 ms physics step

The WBIC+MPC baseline fails an **undisturbed** run under the parity-corrected
environment: `survived=0`, upright for 0.946 s, `mean_roll` 1.59 rad (~91 deg),
`mean_z` 0.278 against a commanded 0.32.

This was bisected to a single commit, one no-force episode per commit with a
full rebuild and install each time:

| commit | change | survived | mean_roll | mean_z |
|---|---|---|---|---|
| `7ff11f0` | pre-branch base | 1 | 0.0116 | 0.3029 |
| `b8214f2` | T1 per-joint torque limits | 1 | 0.0116 | 0.3029 |
| `b097662` | T4 shared friction | 1 | 0.0122 | 0.3016 |
| `1d2b18e` | T5 shared body height | 1 | 0.0088 | 0.3211 |
| `5dc50fa` | T6 floating-base weight | 1 | 0.0088 | 0.3211 |
| `ee2bb21` | **T7 control rate** | **0** | **1.5915** | **0.2780** |

### Root cause: physics fidelity, not control rate

`MdlSimDriver.cc:438` advances the simulator by the *module manager's* step
period:

```cpp
_integrate(CLOCK_TO_SEC(_mgr->getStepPeriod()));
```

and `_integrate` contains a branch that shrinks the MuJoCo timestep when the
remaining time is smaller than it:

```cpp
if (remaining_time < _model->opt.timestep) {
    _model->opt.timestep = remaining_time;   // temporarily shrink
    mj_step(_model, _data);
    _model->opt.timestep = original_timestep;
    break;
}
```

Before T7 the control period was 1000 us, so `dt` = 0.001 was smaller than the
0.002 model timestep and **MuJoCo silently integrated at 1 ms substeps**. T7 set
the control period to 2000 us, so `dt` now matches the timestep and integration
runs at a full **2 ms**.

T7 therefore changed two things at once — control rate *and* physics fidelity —
because in this codebase **integration accuracy is coupled to controller rate**.

Separating them experimentally settles which one matters:

| control rate | physics step | survived | mean_roll |
|---|---|---|---|
| 1 kHz | 1 ms | 1 | 0.0088 |
| 500 Hz | **2 ms** | **0** | **1.5915** |
| 500 Hz | **1 ms** | **1** | **0.0065** |

**The baseline is fine at 500 Hz.** What it cannot tolerate is a 2 ms
integration step for this contact-rich quadruped.

An earlier hypothesis that the corrected torque limits were responsible — that
the baseline had been standing on unphysical actuator authority — is **refuted**
by the T1 row above.

### Current configuration (decided, verified)

500 Hz control + 2 ms physics for **both** pipelines. Verified live:

- `PARITY step_period_us=2000` from both the native binary and the RL runtime
- `scene.xml` declares `<option timestep="0.002" />`
- instrumenting `_integrate` on the baseline gave `dt=0.002 timestep=0.002
  steps=1`, i.e. exactly one `mj_step` per control tick
- `parity_check.py` reports `parity OK - 12 shared parameters match`, exit 0

Note: the shrink branch still fires every tick (`shrunk=1`) because
`target_time - _data->time` loses precision once sim time is large, so the step
is *approximately* rather than exactly 0.002.

---

## 2. Beta training

Trained under `envpool_train_Beta1.toml`, which inherits every corrected shared
parameter. Pre-flight parity on the training config confirmed
`max_torque=23.700 23.700 45.430`, `contact_mu=0.450`, `body_height=0.320`,
`step_period_us=2000`, `Kd_body=30.000`, `Kp_foot=550.000`.

`floating_base_weight` = **10** during training, via `[rl_command_source]`. This
is separable by design and may differ between training and inference; it must be
equal across controllers in any compared run and stated with the results.

| stage | steps | LR | rolling `ep_rew_mean` |
|---|---|---|---|
| 1 | 10.0M | 1e-5 | 34.2 -> 32.7 |
| 2 | 12.5M | 5e-6 | 31.4 -> 40.5 |
| 2b | 12.5M | 5e-6 | 37.9 -> 46.5 |

35.1M steps total, final `ep_rew_mean` 46.4. No stage stalled: an early-stopping
detector (rolling mean over 8 iterations, patience 15) reported
iterations-since-best = 0 at the end of both 5e-6 stages.

Stage 1 was cut from Alpha's 20M to 10M on evidence from Alpha's own curve, which
peaked near 7.5M (30.9) and then *declined* to 20.8 by 20M — ending below its own
1M value.

Measured gait period: **`GAIT_PERIOD_BETA` = 0.3982 s** (6.7700 s over 17 contact
rising edges on the settled undisturbed gait). The pre-parity `GAIT_PERIOD_*`
values do not transfer.

---

## 3. Beta under disturbance

Downward impulse, 0.2 s pulse, 10 episodes per cell.

| impulse | force | survival | mean_z | z-2sd | peak_roll | peak_pitch |
|---|---|---|---|---|---|---|
| 28 N.s | 140 N | 10/10 | 0.338 | 0.320 | 0.047 | 0.036 |
| 36 N.s | 180 N | 10/10 | 0.337 | 0.314 | 0.050 | 0.046 |
| 44 N.s | 220 N | 10/10 | 0.336 | 0.308 | 0.054 | 0.057 |
| 60 N.s | 300 N | 10/10 | 0.334 | 0.296 | 0.063 | 0.080 |
| 80 N.s | 400 N | 9/10 | 0.326 | 0.206 | 0.116 | 0.102 |
| 100 N.s | 500 N | 0/10 | 0.286 | 0.182 | 0.111 | 0.120 |

Beta's own cliff lies between 80 and 100 N.s. The failure boundary coincides with
`z - 2sd` crossing the 0.20 m healthy floor (0.206 at 80 N.s, 0.182 at 100 N.s) —
the same mechanism the spec describes for X, at a far higher load. 500 N is about
3.4x the robot's ~147 N body weight.

At 36 N.s — where the X generation went 16/16 -> 0/16 — Beta is 10/10 with the
trunk dipping about 2 cm.

**This is not a like-for-like comparison with X.** The X figures were produced
under the old environment (65 N.m torque limits, mu 0.12 cones, 0.30 m height,
1 ms physics). Per the spec's own consequences section, pre-fix and post-fix data
must not be mixed. What the table shows is Beta's absolute capability, not a
controlled improvement over X.

---

## 4. Beta undisturbed metrics (10 episodes)

**Economy**

| metric | value |
|---|---|
| mechanical CoT (absolute) | 0.623 +/- 0.010 |
| mechanical CoT (positive work) | 0.266 +/- 0.004 |
| mean abs power | 69.4 +/- 4.2 W |
| mean positive power | 29.6 +/- 1.9 W |
| energy per episode | 382 +/- 23 J |

The two CoT conventions differ by 2.3x; state which is used.

**Actuation** (limits 23.7 / 23.7 / 45.43 N.m)

| joint | RMS | peak |
|---|---|---|
| abad | 1.66 | 5.91 |
| hip | 3.10 | 11.38 |
| knee | 8.27 | 24.57 |

`torque_saturation_fraction` = **0.0000**. This is now a real measurement: before
Task 1b it was scored against a single 65 N.m scalar that no joint could reach.
Beta's worst case is the knee at 54% of its limit, so it is not buying stability
by saturating.

**Locomotion and posture**

| metric | value |
|---|---|
| forward velocity | 0.756 +/- 0.039 m/s |
| vx RMSE vs command | 0.064 +/- 0.023 m/s |
| trunk height | 0.342 +/- 0.001 m |
| peak roll / pitch | ~0.01-0.02 rad |
| contact duty (fl/fr/rl/rr) | 0.506 / 0.494 / 0.494 / 0.506 |

Gait is a clean symmetric trot, diagonal pairs matched within 1.2%.

**Open issue.** Mean trunk height is **0.342 m against a commanded 0.320 m** — a
systematic 22 mm overshoot, far larger than the 1.3 mm episode-to-episode
variability. Task 5 existed to make both controllers command the same height; if
Beta holds 0.342 while WBIC holds 0.320, that posture confound is not removed,
only relocated from the command into the policy's behaviour. Worth resolving
before publication.

`tracking_settling_time_s` reads 0.000 in every episode, which most likely means
the metric is not meaningful for an undisturbed run rather than that settling is
instantaneous.

---

## 5. Plan steps not completed

- **Step 1 (Alpha regression).** Not possible here. Alpha's sweep lives on
  another machine, as the spec notes. The `down` cliff can therefore be
  confirmed for X but not for Alpha, and the spec's headline claim should be
  narrowed to X unless that data is copied over.
- **Step 2 (floating-base-weight sweep).** Skipped. `fbw = 10` rests on a prior
  finding rather than a fresh post-parity sweep.
- **Steps 6-7 (full B-vs-Beta sweep, J50).** Blocked by section 1: any
  comparison right now measures Beta against a fallen baseline.

## 6. Options for the baseline

1. **Retune WBIC's gains for a 2 ms step.** Keeps the agreed configuration.
2. **Decouple integration from control rate** (model timestep 0.001, control
   period held at 2000 us). Restores stability at true 500 Hz parity, but changes
   Beta's training environment and so needs a retrain (~2 h at observed rates).
3. **Report the asymmetry** as a finding about WBIC's dependence on fine
   integration, and compare with the baseline at 1 ms.
