# Residual formulation

This is the single most important structural fact in the study, and the one a
paper draft is most likely to get wrong.

**The policy does not output joint torques.** It outputs a 25-dimensional
residual that modifies the *inputs* of the same WBIC + MPC stack described in
`baseline_controller.md`. The model-based controller still computes the
torques. Setting every action to its neutral value does not disable the
robot; it returns something close to the baseline.

This bounds what the policy can possibly do. It can only add capability where
the baseline's formulation has slack to be exploited, and it inherits every
hard limit of the underlying stack — torque ceilings, friction cone, the trot
contact schedule.

## Action space — 25 dimensions

All actions are in `[-1, 1]` and are affinely mapped in
`src/modules/MdlRLCommandSource.cc` (decode block at lines 315–362).

| idx | quantity | maps to | limit / source |
|---|---|---|---|
| 0 | body velocity residual, x | ±0.5 m/s | `policy_linear_limit` |
| 1 | body velocity residual, y | ±0.5 m/s | `policy_linear_limit` |
| 2 | body yaw-rate residual | ±0.3 rad/s | `policy_yaw_limit` |
| 3–14 | per-leg foot force, leg-major `[Fx, Fy, Fz]` | Fx,Fy: ±50 N; **Fz: [0, 250] N** | `force_xy_limit`, `force_z_max` |
| 15–22 | per-leg footstep offset `[dx, dy]` | × 0.5 | `residual_xy_scale` |
| 23 | body height residual | ±`height_residual_limit` | reaches `pBody_des[2]` |
| 24 | gait phase rate `delta_theta` | `[0.0, 0.01]` | `phase_delta_min/max` |

Notes that matter for a correct description:

- **Index 23 (height) and index 24 (phase rate) were added in the Gamma1
  generation.** Earlier work in this repository has a 23-action space. Any
  checkpoint from before that generation is not loadable against this
  environment.
- **Fz is one-sided**, mapped to `[0, 250]` N, not `[-250, 250]`. A neutral
  action of 0 therefore commands 125 N of vertical foot force, not zero. This
  asymmetry is why `ComputeActionMagnitudePenalty` explicitly *skips* the
  per-leg Fz channels (`humanoid.h:202`) — penalising them toward zero would
  penalise the physically neutral command.
- **Phase rate is also one-sided**, `[0, 0.01]`, with nominal 0.005 at the
  midpoint. The linear `kPhaseDelta` penalty is zero only at action = -1,
  i.e. it actively rewards *slowing* the gait.
- The velocity residual is added to a per-episode sampled base command; see
  `01_training/environment.md`.

## Observation space — 54 dimensions

Assembled in `FillObservation` (`humanoid.h:575`), in this exact order:

| idx | contents | dim |
|---|---|---|
| 0 | commanded body x-velocity | 1 |
| 1–3 | body linear velocity (body frame) | 3 |
| 4–6 | body angular velocity (body frame) | 3 |
| 7–9 | roll, pitch, yaw | 3 |
| 10–21 | joint positions, 4 legs × 3 | 12 |
| 22–33 | joint velocities, 4 legs × 3 | 12 |
| 34–37 | per-leg contact state (binary) | 4 |
| 38–49 | foot position in body frame (hip + leg vector), 4 legs × 3 | 12 |
| 50–51 | sin, cos of mean swing phase across the four legs | 2 |
| 52 | base height z | 1 |
| 53 | desired height | 1 |

Two design notes recorded in the source, both of which fixed real defects and
both of which a paper should mention if it describes the observation:

- **All four legs' foot positions are observed.** Before Gamma1 only the front
  pair was written, so a backward push loaded exactly the legs the policy could
  not see (`humanoid.h:652`).
- **Height and its reference are both observed** (indices 52, 53). The reward
  has always penalised `|z - z_ref|`, but neither term was observable, so the
  height task was partially observed and the policy could not close the loop
  on it. An earlier generation settled 4.6 cm below the commanded stance for
  this reason.

**There is no observation of the external push.** The policy sees only its
consequences through the state. This is the correct setting for push recovery
and should be stated explicitly in the paper.

Non-finite observations and actions are replaced with zeros and logged
(`humanoid.h:454`, `825`); a non-finite reward forces termination.
