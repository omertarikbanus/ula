# Reward function

Defined in `LocomotionReward` (`envpool/envpool/mujoco/gym/humanoid.h:65-160`).
Described in the source as "Cassie-inspired".

## Form

Ten terms. Each is an instantaneous **penalty** `p_i`, converted to a reward by
`r_i = exp(-p_i)` and then weighted:

```
R = sum_i  w_i * exp(-p_i)                    if healthy
R = -10.0                                     if unhealthy
```

The exponential means every term is bounded to `(0, 1]`, so no single term can
dominate through magnitude — only through its weight. It also means the
gradient vanishes for large penalties, which matters for interpreting the
failure cases: once the robot is far outside the height band there is almost no
shaping signal left, and the `-10` termination penalty is doing the work.

## Weights and penalties

| term | weight | penalty |
|---|---|---|
| `base_zpos` | **0.35** | `20.0 * abs(z - 0.32)` |
| `base_xvel` | 0.25 | `3.0 * abs(vx - 0.8)` |
| `base_orientation` | 0.15 | `50.0 * (1 - q · q_neutral)` |
| `base_straight` | 0.15 | `5.0 * abs(y) + 3.0 * abs(vy)` |
| `base_zvel` | 0.10 | `3.0 * abs(vz - 0.0)` |
| `action_smooth` | 0.10 | `ComputeActionSmoothPenalty(a, a_prev)` |
| `phase_delta` | 0.05 | `max(0, a[24] + 1)`, linear |
| `action_magnitude` | 0.05 | `sum a_i^2`, excluding idx 24 and per-leg Fz |
| `base_linear_accel` | 0.025 | `norm(a_lin)^2` |
| `base_angular_vel` | 0.025 | `norm(omega)^2` |

Weights sum to 1.25, not 1.0. The reward is therefore not normalised to a unit
scale; absolute reward values are not comparable to other papers' and should
not be quoted as such.

## Points a paper must get right

**Height is the largest single weight (0.35) and the steepest penalty scale
(20.0/m).** The source records why: at the previous scale of 3.0 a 4.6 cm sag
cost 13% of one term, or 3.9% of total reward, and a policy duly rode 4.6 cm
low. At 20.0 the same sag costs 60% of the term. This is a **height-holding
reward, not a push-recovery reward** — nothing in it references the external
force. Push recovery is learned only because pushes occur during training and
falling ends the episode.

**`base_straight` penalises lateral position and velocity** (`5.0*|y| + 3.0*|vy|`).
This is a direct disincentive against lateral motion, and it applies while the
robot is being pushed laterally. It is a plausible contributor to the lateral
results and cannot be ruled out as one.

**There is no explicit survival or alive bonus in the ten terms.** A
`healthy_reward` config value of 1.0 exists and is reported in the `info`
dict, but the total reward uses `reward_result.total` or `-10.0`; the alive
bonus is not added to the training signal. Do not describe this as a
survival-bonus formulation.

**The velocity reward reference tracks the policy's own residual.**
`UpdateRewardReferences()` (`humanoid.h:728`) sets

```
xdot_ref = runtime_->desiredVelocity().body_velocity[0]
```

and that quantity is `_effective_desired`, which
`MdlRLCommandSource::applyCommand_()` assembles as
`sampled_base_vx + residual_vx` (action 0), clamped to ±1.5 m/s. The policy
therefore **moves its own velocity target** by up to ±0.5 m/s. It can reduce
the `base_xvel` penalty by changing what it asks for rather than by tracking
better, and it observes the shifted target directly at observation index 0.

This is a live reward-hacking channel and it should be stated in the paper, or
at minimum not contradicted. Two mitigations bound it but do not close it: the
±0.5 m/s clamp on the residual, and the `action_magnitude` penalty
(weight 0.05) which does include index 0.

**The height reference is deliberately protected against the same exploit, and
the velocity reference is not.** The source comment at `humanoid.h:739` is
explicit: `z_ref` is set from `runtime_->nominalBodyHeight()` — the
controller's fixed 0.32 m — and *not* from the commanded height including the
policy's residual, because "it would be free and the sag would return". The
identical argument applies to velocity and was not applied there. This
asymmetry appears to be an oversight rather than a design choice; no source
comment defends it.

Practical consequence for interpreting the results: the survival metric used
throughout `03_results/` does **not** depend on reward at all — it is a
geometric condition on base height (`02_protocol/survival_definition.md`). So
this channel cannot inflate any reported survival number. It bears on *how the
policy was shaped*, not on how it was scored.
