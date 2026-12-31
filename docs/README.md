# ULA documentation

Unified Learning Architecture (ULA) combines a learned walking policy with a
model-based quadruped controller. Run it in MuJoCo or inspect the Unitree Go2 interface.

```bash
make help
```

From the repository root this lists the build, simulator, test and training targets.

```text
User command → learned policy → gait, footsteps and whole-body control → joints
                      ↑                                                   │
                      └────────── state from the robot or simulator ───────┘
```

| I want to … | Start here |
|---|---|
| Build ULA, see it walk and play a checkpoint | [Getting started](getting-started.md) |
| Trace or change the control loop | [Controller](controller.md) |
| Find an observation, action, reward or push setting | [Environments](environments.md) |
| Train or resume a policy locally | [Training](training.md) |
| Train a policy in minutes on a GPU | [Training on the GPU](training.md#on-the-gpu) |
| Submit or fetch a cluster run | [TRUBA](truba.md) |
| Check a checkpoint or run a push sweep | [Evaluation](evaluation.md) |
| Test the Go2 interface and review physical readiness | [Go2 robot](go2.md) |
| Check a method, result or protocol for the paper | [Paper protocol](paper.md) |
| Find a policy and its measured results | [Policies](policies.md) |
| Check outstanding tasks and their evidence | [Open issues](open-issues.md) |

If `make` cannot find `Makefile`, return to the repository root. Pages state when a command
instead needs the dev container or the controller's `bin` directory.
