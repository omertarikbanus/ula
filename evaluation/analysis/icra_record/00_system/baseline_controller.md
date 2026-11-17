# Baseline controller (WBIC + convex MPC)

The baseline, referred to as **WBIC** throughout and tagged `wbic` / controller
`B` in the evaluation harness, is a conventional model-based quadruped
locomotion stack. It is not a strawman: it is the controller the residual
policy is built on top of, and it is the same code in both roles.

## Structure

```
gait scheduler  ->  footstep planner  ->  convex MPC  ->  WBIC  ->  joint torques
   (trot, 0.4 s)      (Raibert-style)    (ground forces)   (QP)     (<= max_torque)
```

- `control_mode = 5`, `use_wbc = 1`.
- Convex MPC solves for ground reaction forces over a horizon
  (`ConvexMPCLocomotion.cpp`); `use_jcqp = 0`, so the dense solver path.
- WBIC (`controllers/wbc/LocomotionCtrl/LocomotionCtrl.cpp`) resolves the MPC
  forces and the task-space objectives into joint torques through a
  hierarchical QP.

## Task gains

| task | Kp | Kd |
|---|---|---|
| body position | `[100, 100, 100]` | `[30, 30, 30]` |
| body orientation | `[100, 100, 100]` | `[10, 10, 10]` |
| foot | `[550, 550, 550]` | `[10, 10, 10]` |
| joint | `[5, 5, 5]` | `[3, 3, 3]` |

`floating_base_weight = 50.0` — the WBIC QP weight on relaxing floating-base
acceleration, against `W_rf = 1` on commanded foot forces. This value is
**identical for the baseline and for the RL runtime** in every comparison in
this record. It is called out because it is separable in principle: a
mismatch here would invalidate the comparison outright.

## State estimation

`cheater_mode = true` — the state estimator is fed ground-truth simulator
state rather than running the Kalman filter on simulated IMU and joint
encoders. **This applies to both controllers equally.**

Consequence for the paper: this study measures control capability under
perfect state information. It does not measure robustness to estimation error,
and no claim in `04_findings/claims.md` may be read as covering that. Listed
in `04_findings/limitations.md`.
