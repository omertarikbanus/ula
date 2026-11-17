# ICRA rerun protocol v1

This protocol supersedes historical single-seed, height-band results. Existing
tables remain archival and must not be mixed with v1 results.

## Fixed comparison contract

- Controllers: MPC+WBIC, learned-GRF+WBIC (`QuadrupedWBC-v0`, 54 actor inputs),
  and Rudin joint-PD.
- One Go2 MJCF, simulator timestep, contact/friction model, actuator limits,
  force injector, initial-condition scenario IDs, and evaluation horizon.
- Ground friction is 1.0, declared by the MJCF on both contact surfaces and
  never overridden from task code. The controller's `contact_mu` is 0.75, the
  same 75 % cone margin the baseline was tuned with. Friction randomisation is
  one shared implementation available to both learned arms, off at evaluation.
- Control rate is **not** matched: Ours runs at 100 Hz and Rudin at 50 Hz. This
  is structural and is reported as a property of the methods, per
  `comparability.md`.
- The disturbance is a **velocity kick**, not a force impulse, in training and
  in evaluation, for every arm. The sweep axis is Δv (m/s); see
  `push_injection.md`. Both learned arms therefore train on the same disturbance
  they are scored on. The residual caveat is that a velocity kick imparts no
  contact impulse and no *directly* applied angular velocity, so neither arm
  trains on push-induced roll/pitch even though `common_fall_v1` scores exactly
  that; this belongs in the limitations, not in the comparability table, because
  it is now symmetric across arms.
- Training uses `envpool_train_v1.toml` (learned-GRF) and
  `envpool_train_rudin.toml` (joint PD), both at +-1.0 m/s. `envpool_train_Gamma5.toml`
  is left untouched: its identity is tied to the archival results.
- Joint gains are controller-specific design choices. They are reported and
  receive a sensitivity study; they are not silently treated as plant changes.
- Controller observations use the noisy sensor/estimator interface. Simulator
  truth is logged only for scoring.

## Outcome definitions

Primary survival uses `common_fall_v1`: simulator-truth base contact force
above 1 N, absolute roll above 0.8 rad, absolute pitch above 1.0 rad,
non-finite truth state, or incomplete 5.5 s post-onset horizon is failure.

Secondary recovery requires a continuous 0.5 s interval within 0.15 m/s of
the external velocity command and within 5 degrees of level roll/pitch. It is
reported separately from survival.

## Design and inference

Train at least three independent seeds per learned method (five preferred),
using the same recipe/checkpoint-selection rule. A scenario ID identifies the
initial condition, onset, pulse, and randomization draw; it does **not** imply
that controllers have equal realized pre-push states.

For each direction, normalized area under the seven-rung survival curve is the
primary estimand. J50 is a descriptive secondary summary. Report all curves.
Use a two-level bootstrap: training seeds at the outer level and shared
scenario IDs at the inner level. Apply Holm correction across six primary AUC
directional tests and, separately, across the 42 exploratory pointwise tests.

## Required studies before submission

- Learned-GRF ablations: zero GRF, no velocity residual, no footstep residual,
  fixed height, fixed gait, zero action, plus an MPC+WBIC baseline.
- Gain sensitivity around the reported joint gains.
- Executable matched robustness matrix: friction, sensor-noise scale, and
  pulse duration (`run.py robustness`). Initial-condition/reset variation is
  already sampled by the scenario IDs. Command-speed, payload/COM, and actuator
  latency require simulator mechanisms that are not yet matched across all
  arms; they are deferred rather than being represented by a misleading proxy.
  Terrain remains explicitly out of scope for this submission.
- Report tracking, transient response, torque/power/CoT, recovery, and failure
  mode in addition to survival.
