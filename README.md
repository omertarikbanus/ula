# ULA — Unified Learning Architecture

ULA teaches a four-legged robot to keep walking when it is pushed or the ground is uneven, and
measures how well it does.

## What ULA does

A learned policy decides how to move, and a model-based controller works out
the joint torques that do it. A hundred times a second the policy adjusts the
body motion, where the feet land, how hard they push, the body height and how
fast the legs cycle. The controller turns those requests into torques, using a
model of the robot, its ground contacts and its motor limits.

Because the two layers are separate, you can inspect and change each one on
its own. You can also compare the result with the same kind of controller
without learning, and with a policy that drives the joints directly.

```text
Motion request → learned policy → model-based controller → joint torques
                      ↑                                   ↓
                State estimate ← sensors ← robot or MuJoCo simulation
```

## What's included

| Component | What it does |
|---|---|
| Controller (`src/controller/`) | C++: state estimation, gait scheduling, footstep planning, model predictive control and whole-body control. |
| RL environments (`src/rl_env/`) | MuJoCo tasks that run in parallel through EnvPool: pushes, bumps, and a joint-position baseline. |
| Training (`src/training/`, `experiments/`) | Proximal policy optimization (PPO) on the CPU, with a launcher and a record of every run. |
| Evaluation (`evaluation/`) | Repeatable push tests, tracking and effort metrics, and plots. |
| Unitree Go2 driver | Runs the same controller on the robot's own interface. Tested only against a simulated Go2 so far. |

## Requirements

- **`rtrobot`, which is not public.** This real-time runtime
  (`third-party/rtrobot`) is a separate project and is not distributed with
  ULA. Nothing builds without it, so a fresh clone only works for people who
  have access to it.
- Linux on x86-64 with AVX, and Docker. No GPU is needed.
- An X display if you want to watch the simulator.

The dev container brings Bazel, Python and everything else.

## Quick start

Clone the repository, build the simulator and watch the robot walk:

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

The simulated Go2 stands up, balances and walks under the model-based controller.
[Getting started](docs/getting-started.md) continues from here: running without a
display, playing a trained policy, the RL environments and the tests.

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

Large parts of the controller come from MIT's
[Cheetah-Software](https://github.com/mit-biomimetics/Cheetah-Software) and from
RoboMETU code by Uluç Saranlı. The Go2 model is Unitree's, and the environments
follow [EnvPool](https://github.com/sail-sg/envpool). [Third-party code](THIRD_PARTY_NOTICES.md)
lists every part and its license.

## License

The code is public to read, but it has no open-source license: all rights are
reserved. Please ask before you use, copy or share it.

Copyright (C) 2026 Ömer Tarık Banuş, except for the
[third-party code](THIRD_PARTY_NOTICES.md), which keeps its own licenses.
