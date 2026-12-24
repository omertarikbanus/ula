# ULA — Unified Learning Architecture

ULA is software for teaching a four-legged robot to walk and testing how it responds to disturbances.

## What ULA does

A walking robot has to adjust when it is pushed or the ground is uneven.
ULA studies how a learned policy can make those adjustments while a
model-based controller handles the mechanics of walking.

The policy can change the requested body motion, where the feet land,
how hard they push, the body height, and how fast the gait advances.
The controller turns those requests into joint torques using an explicit
model of the robot, contact constraints and actuator limits. This split
lets you inspect and change the policy and control layers separately,
and compare the learned controller against a model-based baseline.

```text
Motion request → learned policy → model-based controller → joint torques
                      ↑                                   ↓
                State estimate ← sensors ← robot or MuJoCo simulation
```

## What's included

| Component | What it does |
|---|---|
| C++ controller (`src/controller/`) | State estimation, gait scheduling, footstep planning, model predictive control and whole-body control. |
| RL environments (`src/rl_env/`) | MuJoCo tasks for hierarchical control, joint-position control, push recovery and uneven terrain through EnvPool. |
| Training (`src/training/`, `experiments/`) | CPU training with proximal policy optimization (PPO), plus launchers and run records. |
| Evaluation (`evaluation/`) | Repeatable disturbance sweeps, tracking and effort metrics, and plots. |
| Unitree Go2 support | A low-level interface and a simulator loopback harness; loopback results do not establish physical readiness. |

## Requirements

- **Access to `rtrobot` is required.** The real-time runtime
  (`third-party/rtrobot`) is a separate project and is not distributed with
  ULA. The controller does not build without it. Arrange access to the
  pinned submodule before expecting a fresh clone to build.
- Linux on x86-64 with AVX, Docker, and an X display if you want the viewer.
- The dev container provides Bazel, Python and the runtime dependencies.
  Builds run inside the container with this repository mounted at `/app`.

## Quick start

With access to the required submodules, clone the repo and build the standalone
simulator. The commands below assume an accessible X display:

```bash
git clone https://github.com/omertarikbanus/ula.git
cd ula
git submodule update --init
make docker-build
make docker-up
make controller
make docker-exec
cd /app/src/controller/bin
./sim.sh -c $'[simulation]\nheadless = false\nexternal_force_enable = false\nrealtime = true'
```

The simulated Go2 stands, balances and walks under the model-based controller.
For a headless run, playing a trained policy, installing the RL environments,
or running tests, see [Getting started](docs/getting-started.md).

## Documentation

| I want to … | Read |
|---|---|
| Find the right guide | [Documentation index](docs/README.md) |
| Build from a clone and run the simulator | [Getting started](docs/getting-started.md) |
| Understand or change the control loop | [Controller](docs/controller.md) |
| Work with observations, actions, rewards or pushes | [Environments](docs/environments.md) |
| Train or resume a local policy | [Training](docs/training.md) |
| Run a cluster job | [TRUBA](docs/truba.md) |
| Test a policy or reproduce a sweep | [Evaluation](docs/evaluation.md) |
| Test the Go2 interface and assess hardware readiness | [Go2 robot](docs/go2.md) |
| Find the experiment definitions | [Paper protocol](docs/paper.md) |
| Choose a policy and find its settings | [Policies](docs/policies.md) |
| See known limitations and open work | [Open issues](docs/open-issues.md) |

## Hardware safety

This code can command a real Go2. Start in simulation and read the
[Go2 bring-up gates](docs/go2.md#physical-bring-up-gates) before connecting a robot.
Passing simulator tests does not authorize physical motion.

## Status and help

ULA is research software. Report build failures, unexpected simulator behavior
and documentation problems in [GitHub Issues](https://github.com/omertarikbanus/ula/issues).
Include the command, repository revision and relevant logs. Training checkpoints
and generated results belong in local `data/`, outside version control.

## Credits

Parts of the controller (rigid-body dynamics, WBC/WBIC and the convex MPC) are
derived from MIT's Cheetah-Software and keep their original notices.

## License

Copyright (C) 2026 Ömer Tarık Banuş. A license has not been chosen yet; until
then, all rights are reserved.
