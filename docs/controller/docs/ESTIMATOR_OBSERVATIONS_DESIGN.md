# Disturbance Estimates as Policy Observations: Pilot Design

*Draft, 2026-12-06.*

## Motivation

The Epsilon policy sees contact flags taken from the gait schedule, and it
never sees whether its commanded foot forces are realized. The CASE 2024
estimator recovers both from proprioception. Does observing them improve push
recovery?

## Hypotheses

- **H1:** Estimated foot forces improve recovery.
- **H2:** Adding the estimated body force improves recovery further. The
  estimator sees a kick as an impulse, and its 0.3 s window turns that impulse
  into a signal of the kick's direction and size, which the single-frame
  observation lacks.
- **H3:** Removing the contact flags hurts recovery, and estimated contact
  improves it.

## Conditions

| | Policy also observes |
|---|---|
| B | nothing (baseline) |
| E1 | estimated foot forces |
| E2 | estimated foot and body forces |
| P1 | true foot forces (upper bound) |
| T | joint torques (control) |
| C0 / C2 / C3 | contact flags: none / estimated / true |

Everything else is the same across conditions: Epsilon's recipe, the
controller, the build, the estimator as ported, Epsilon's foot model, 85 M
steps and seed 0. B is retrained, because the physics stack changed since
Epsilon was trained.

Estimated contact uses a per-leg force solved from the observer's joint
disturbance torques, with a threshold set once against the simulator.

The contact conditions change only what the policy observes. The controller
still switches stance from the gait schedule.

## Evaluation

- The ICRA push-recovery sweep, unchanged. The grid score is the primary
  metric.
- Walking without pushes is also reported for every condition: tracking
  error, torque and cost of transport.
- With one seed, this is a screen. Epsilon's three seeds (77.4, 76.1, 78.4)
  put the noise on a difference between two single-seed runs at 1.6 points
  (1 SD). A condition goes to a multi-seed study if it differs from B by
  3.3 points (2 SD) or more.
- Before training, check that the estimator does not change the robot's
  motion.
- After training B, check that it lands within the same 3.3 points of Epsilon.

## Threats

- One seed per condition.
- Estimated forces partly echo the policy's own command; P1 and T separate
  that echo from new information.
- The known Coriolis issue in the estimator is kept as in the original.

## Phase 2

Multi-seed confirmation, force pushes, contact-driven controller, estimator
fixes, sphere foot, and hardware.
