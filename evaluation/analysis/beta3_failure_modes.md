# Why Beta3 loses `down`, and what to change

**Date:** 2026-09-05
**Data:** `analysis/20260903_B_vs_Beta3_1ms` (146 cells, 1460 episodes, 1 ms physics /
500 Hz control), `analysis/j50_table.csv`.

## 1. The headline defect: Beta3 rides 4.6 cm too low

Mean trunk height, undisturbed and at low impulse:

| controller | mean_z | clearance to the 0.20 m failure floor | `down` J50 |
|---|---|---|---|
| WBIC   | **0.320 m** | 0.120 m | **93.0 N.s** |
| Beta3  | **0.274 m** | 0.074 m | **40.8 N.s** |

Clearance ratio 1.62x, `down` J50 ratio 2.28x. A downward impulse is spent
entirely on eating clearance, so the axis measures ride height almost directly.
Beta3 starts the push already 4.6 cm into WBIC's margin.

This is not a tuning subtlety. It is three different height targets in one system:

| where | value | source |
|---|---|---|
| RL reward reference `z_ref` | **0.350 m** | `humanoid.h:309,354` -- `desired_h = reset_body_height_`, bound default 0.35, **never overridden** (`train.py` passes only `sim_config_path`) |
| controller commanded `body_height` | **0.320 m** | `config/default/control_params.toml`, asserted by `test_body_height_is_configured` |
| evaluation failure floor `healthy_z_min` | **0.200 m** | `humanoid.h:189` |

WBIC is held to 0.320 and delivers 0.320. The RL policy is asked for 0.350 and
delivers 0.274 -- it misses its own target by 7.6 cm and nobody notices, because:

## 2. The height term has no authority

`LocomotionReward` (humanoid.h:37-145), weights summing to 1.05:

```
base_xvel 0.25 | base_zvel 0.10 | base_zpos 0.20 | base_orientation 0.15
base_straight 0.15 | base_linear_accel 0.025 | base_angular_vel 0.025
action_smooth 0.10 | phase_delta 0.05
```

`penalty = 3*|z - z_ref|`, `reward = exp(-penalty)`, weight 0.20. So:

| z | weighted term | reward lost (of 1.05) |
|---|---|---|
| 0.350 (on target) | 0.2000 | 0     |
| 0.320 (WBIC)      | 0.1828 | 0.017 |
| 0.274 (Beta3)     | 0.1592 | **0.041 = 3.9 %** |

**Sitting 7.6 cm below target costs the policy 3.9 % of its reward.** Any
stability or smoothness gain from crouching buys that back immediately. The term
is also *symmetric* -- riding high costs exactly as much as riding low, though
only riding low can kill the robot.

The same slackness explains the velocity drift the line shows across stages
(mean_vx 0.756 -> 0.656 -> 0.638 against a commanded 0.8): at 0.638 the policy
forfeits 0.096, i.e. 9.2 %, and still prefers it.

**Nothing in the reward measures disturbance rejection at all.** The policy is
optimising velocity + orientation + smoothness; push survival is only implicit
via the -10 unhealthy terminal. Posture and speed are cheap to sell, and every
stage sold some.

## 3. The vertical axes are lever-starved

Fitted logistic slopes:

| axis | WBIC | Beta3 |
|---|---|---|
| fwd/back/left/right | -0.15 .. -0.26 | -0.14 .. -0.25 |
| up   | -0.19 | **-1.43** |
| down | -0.28 | **-0.82** |

Beta3's vertical dose-response is 5-10x steeper than anything else in the table
-- a near step function. That is a saturation signature, not a robustness
gradient. The action space (24 dims, `MdlRLCommandSource.cc:313-352`) explains it:

| disturbance | levers available to the policy |
|---|---|
| horizontal | `residual_vx`, `residual_vy`, `residual_yaw`, per-leg `Fx`/`Fy` (+-50 N), per-leg footstep `dx`/`dy` (+-0.5) |
| vertical   | per-leg `Fz` only -- and it is mapped to **`[0, force_z_max]`**, unilateral (`:344`), with footstep `dz` **hardcoded to 0** (`:347`) and **no `vz` residual** |

Horizontal gets five coordinated levers; vertical gets one, one-sided. The
episode metrics show the policy running out: on `up`, Beta3 saturates torque at
45 N.s (`torque_peak 45.4 N.m`, the knee limit) and survives 10/10; at 60 N.s it
is airborne (`mean_z 0.434`) with `torque_peak` collapsed to 33 -> 14.5 N.m and
survives 0/10. It has nothing left to command.

## 4. On "we trained too much"

Not supported by the evidence.

- **The extra training did nothing, in either direction.** The Beta3 stage-4
  fine-tune (+2.36 M steps @ LR 1e-6) was a measured null result. If overtraining
  were the failure mode, more steps would have degraded something. Nothing moved.
- **Beta1 beats Beta3 on exactly one axis of six.** `down` >80 vs 37.5 (2 ms-era
  numbers). On the other five Beta1 is worse by 2-3x, and its worst axis is 18.3
  against Beta3's 37.5.
- **Beta1's `down` is a posture artifact, not competence.** Beta1 trained against
  an effective `[12, 12, 21] N` -- essentially undisturbed -- because of the
  `_curriculum_scale` guard bug (`docs/force_curriculum_scale_bug.md`). With no
  disturbance pressure it never learned to crouch, so it kept the neutral-action
  posture. `envpool_train_Beta1.toml` states that posture's height directly:
  *"250 N against 147 N of weight rides the robot at 0.398 m."*

  **Testable prediction:** Beta1's undisturbed `mean_z` is ~0.35-0.40, well above
  Beta3's 0.274. One noforce cell settles it.

So the regression across the line is real, but it is the policy *selling ride
height and forward speed* for disturbance survival -- because the reward prices
both far too cheaply -- not gradient-step damage. The good news: that is
recoverable without giving back Beta3's 2-3x lateral gain.

## 5. What to change, ranked by expected J50 per unit of work

### 1. Fix the height reference and give it authority (config + one constant)
- Set the RL reference to the controller's commanded height so all three
  pipelines agree: `reset_body_height` 0.35 -> **0.320**. It is already a bound
  envpool key -- one entry in `train.py`'s `env_config`, no new code. This is the
  same parity principle as Task 5's shared body height; right now RL and WBIC are
  being asked for different postures and only WBIC's is checked.
- Raise `base_zpos` from 0.20 and/or make the penalty **one-sided** (penalise
  `max(0, z_ref - z)` only). Clearance is the entire `down` mechanism; a
  symmetric term spends half its gradient on the harmless direction.
- Expected: recovering 4.6 cm restores ~60 % of the clearance gap to WBIC. This
  is the single largest number in the comparison table.

### 2. Select checkpoints on worst-axis J50, not `ep_rew_mean`
The reward does not measure what the thesis measures, so `ep_rew_mean` cannot
rank checkpoints for push recovery. The sweep harness already produces the right
number. Cheap, and it retires "train longer and hope" -- which stage 4 already
showed is a null.

### 3. Re-enable reference-height randomisation (`humanoid.h:433-436`)
Currently commented out. Randomising `desired_h` forces the policy to *track*
height rather than settle into one posture, which is what let it drift to 0.274.

### 4. Per-axis force curriculum (code: one scalar -> three)
`_curriculum_scale` is a single scalar across x/y/z, so it pins **total**
difficulty at its ~60 %-survival equilibrium and every axis gain is paid for by
another. That is exactly the Beta1 -> Beta2 -> Beta3 `down` oscillation
(>80 -> 28.3 -> 37.5) as the ceiling ratio went 1.75 -> 1.0 -> 1.6. Already parked
in `docs/archive/gamma-line-record.md`; it is the structural ceiling on worst-axis robustness.

### 5. Give the vertical axis a lever (code)
Either free the footstep `dz` residual (hardcoded 0) or add a `vz`/height
residual to the velocity command, so vertical has more than a unilateral `Fz`.
This is what the -1.43 / -0.82 slopes are asking for. Larger change; do 1-4 first
and re-measure, since fixing ride height may move `down` far enough on its own.

## 6. Cheapest decisive next experiment

Retrain Beta3 with **only** change 1 (height reference 0.320 + weight raised or
one-sided). Everything else held. If undisturbed `mean_z` comes back to ~0.32 and
`down` J50 rises well above 40.8 while lateral holds near 68/58, the diagnosis is
confirmed and the worst-axis number improves without touching the curriculum.

---

# Addendum, 2026-09-05 -- two findings that reorder section 5

Found while tracing the height reference and the action space.

## A. The policy cannot observe its own height

`FillObservation` (`humanoid.h:525-619`) writes exactly 46 values:

```
cmd_vx(1) + vBody(3) + omegaBody(3) + rpy(3) + q(12) + qd(12)
+ contact(4) + foot_pos_body for legs 0,1 ONLY(6) + sin/cos gait phase(2) = 46
```

**`last_state_est_.position[2]` is never written. Neither is `desired_h`.**

The policy is penalised for `|z - z_ref|` and has **no feedback channel for
either term**. It infers height only implicitly from joint angles. This is a
better explanation for the 0.274 m sag than reward weighting alone: you cannot
servo a quantity you cannot perceive.

Two consequences:

1. **Section 5 fix 1 is incomplete.** Retargeting `z_ref` to 0.320 asks the
   policy to hit something invisible. Add `z` and `desired_h` to the observation
   (46 -> 48) *before* or *with* the reward change.
2. **Section 5 fix 3 is wrong as written.** Randomising `desired_h` while
   neither `z` nor `desired_h` is observable makes the task partially observed --
   the policy is punished for an error it cannot see. Strictly worse than the
   status quo. It only becomes the right move after the observation is fixed.

Also: foot positions are logged for **legs 0 and 1 only** (front). The rear feet
are invisible to the policy. Candidate explanation for the fore/aft asymmetry
(fwd 71.0 vs back 53.3) -- a backward push loads exactly the legs it cannot see.

## B. `floating_base_weight` differs between training and evaluation

| | value | source |
|---|---|---|
| training (Beta1/2/3) | **10.0** | `envpool_train_Beta1.toml [rl_command_source]`, inherited by Beta2 -> Beta3 |
| evaluation | **50.0** | `forces.py:120` `RL_BASE_CONFIG = envpool.toml` -> inherits `control_params.toml:81` |

By the realisation slope measured in Beta1's own config comment
(W=1000 -> 0.02, W=100 -> 0.19, W=10 -> 0.76), the policy's commanded foot forces
are executed at roughly **half** the authority they had in training.

This is deliberate -- parity requires both controllers to share the weight, and
`control_params.toml:79-80` says as much. But it means Beta3 is scored off its
training distribution, and it is a plausible additional contributor to the
vertical cliff (a learned response the QP now only partially executes).

Config-traced, **not log-confirmed**: the run's `PARITY` lines were not captured
in `results/20260903_B_vs_Beta3_1ms.console.log`. Worth confirming from a fresh
run before it goes in the thesis. If confirmed, either retrain at 50 or report
the mismatch.

## C. No action commands body height (answers "which action sets the reference")

| path | line | value |
|---|---|---|
| WBIC baseline | `ConvexMPCLocomotion.cpp:120,462` | 0.320, constant |
| RL path | `MdlRLLocomotionState.cc:184-186` | 0.320, constant |

Both hand WBIC the same constant. The 24 actions are 3 velocity residuals, 12
foot forces, 8 footstep xy residuals, 1 phase delta -- **none touches
`pBody_des[2]`**.

Beta3 reaches 0.274 indirectly: the QP trades tracking `pBody_des` (weight
`floating_base_weight`) against honouring commanded `Fr_des` (weight 1); the
policy commands `Fz` below what holds 0.320 and the QP partially obeys. The
policy has **force** authority but no **height** authority -- it can push the
body off the reference, but cannot move the reference.

## Revised order for section 5

1. **Observation: add `z` and `desired_h`** (46 -> 48). Precondition for
   everything else about height. May fix the sag on its own.
2. **Reward: reference 0.35 -> 0.320, raise `base_zpos`, make it one-sided.**
3. **Checkpoint selection on worst-axis J50** rather than `ep_rew_mean`.
4. **Confirm / resolve the `floating_base_weight` train-eval mismatch.**
5. **Height randomisation** -- only after 1.
6. **Per-axis curriculum** (single scalar makes axis gains zero-sum).
7. **Vertical lever**: free footstep `dz`, or add a `vz`/height residual.
