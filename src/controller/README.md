# quadcontrol: hierarchical quadruped locomotion control

`quadcontrol` is a modular locomotion stack for simulated and physical
quadrupeds. It combines gait scheduling, footstep planning, convex model
predictive control, whole-body impulse control, state estimation, and an
EnvPool-backed reinforcement-learning runtime. Modules communicate through a
shared Blackboard and run under the `rtrobot` real-time framework.

The current research studies a hierarchical residual-learning controller whose
policy modifies task-space references, desired ground reaction forces,
footsteps, body height, and gait cadence while retaining the structured
model-based stack beneath it. The ICRA comparison uses three methods: Kim et
al.'s MPC+WBIC controller, a Rudin et al. end-to-end joint-PD policy, and the
proposed controller.

Start with:

- [`docs/ICRA_PAPER_REFERENCE.md`](docs/ICRA_PAPER_REFERENCE.md) for the
  authoritative paper-facing method, training, comparison, and protocol;
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the software architecture;
- [`evaluations/README.md`](evaluations/README.md) for the evaluation harness;
- [`agents.md`](agents.md) and the workspace `AGENTS.md` for build and operating
  rules.

The Doxygen entry point remains [`doc/mainpage.md`](doc/mainpage.md). Generated
HTML, when present, is under `doc/html/`.
