# controller (formerly quadcontrol)

A modular locomotion stack for simulated and physical quadrupeds. It combines
gait scheduling, footstep planning, convex model predictive control, whole-body
impulse control, state estimation, and an EnvPool-backed reinforcement-learning
runtime. Modules communicate through a shared Blackboard and run under the
`rtrobot` real-time framework.

The current research studies a hierarchical residual-learning controller whose
policy modifies task-space references, desired ground reaction forces,
footsteps, body height, and gait cadence while retaining the structured
model-based stack beneath it. The ICRA comparison uses three methods: Kim et
al.'s MPC+WBIC controller, a Rudin et al. end-to-end joint-PD policy, and the
proposed controller.

Build and run instructions are in the repository's root [`README.md`](../../README.md)
and [`AGENTS.md`](../../AGENTS.md). Start with:

- [`docs/ICRA_PAPER_REFERENCE.md`](../../docs/controller/docs/ICRA_PAPER_REFERENCE.md)
  for the authoritative paper-facing method, training, comparison, and protocol;
- [`docs/ARCHITECTURE.md`](../../docs/controller/docs/ARCHITECTURE.md) for the
  software architecture;
- [`evaluation/README.md`](../../evaluation/README.md) for the evaluation harness.

The Doxygen entry point remains
[`doc/mainpage.md`](../../docs/controller/doc/mainpage.md); generated HTML, when
present, is under `docs/controller/doc/html/`.
