# ULA — Unified Learning Architecture

ULA is a quadruped locomotion stack that combines a learned policy with a
model-based whole-body controller. A PPO policy chooses body velocity commands,
stance forces, footstep adjustments, body height and gait cadence; a
model-based layer (gait scheduler, footstep planner, whole-body impulse control
(WBIC) and convex MPC) turns those choices into joint torques. The policy stays
small and the controller keeps the robot physically consistent.

The repository contains the controller, the reinforcement-learning
environments, the training scripts and the disturbance-recovery evaluation
used in our experiments, all built with one Bazel graph.

## Repository layout

```
src/controller/   C++ controller: WBC/WBIC, convex MPC, state estimation,
                  supervisor, MuJoCo simulation driver, configs, Go2 model
src/rl_env/       QuadrupedWBC-v0/v2/v3 and QuadrupedPD-v1 environments
                  (C++ EnvPool environments with pybind11) and the
                  ula_envs Python package that registers them
src/training/     PPO training (Stable-Baselines3) and an rsl_rl baseline
evaluation/       disturbance-recovery harness, analysis and figure scripts
experiments/      train.sh, the training launcher
bazel/            BUILD files for external source checkouts
third-party/      envpool, rsl_rl (submodules), Goldfarb_Optimizer, qpOASES
docker/           the development image
docs/             controller architecture and the paper-facing method notes
```

## Requirements

- Linux on x86-64 with AVX, and Docker.
- The real-time runtime library `rtrobot` (`third-party/rtrobot`). It is a
  separate, third-party project and is **not** distributed with this
  repository; the controller does not build without it.

## Build and run

Everything builds with Bazel 9 inside the dev container `ula-dev`
(Ubuntu 24.04, Python 3.12). The repository is mounted at `/app`.

```bash
git submodule update --init      # once, after cloning
make docker-build                # build the ula:dev image (once)
make docker-up                   # start the container
make run                         # build and install the ula_envs wheel, run a smoke test
make controller                  # build the simulator, install it into src/controller/bin
make test                        # bazel test //...
make train NAME=<run> ARGS="..." # train; output goes to data/<run>/
make help                        # all targets
```

Run the stand-alone simulator from `src/controller/bin`:

```bash
cd src/controller/bin && ./sim.sh
```

Use the environments from Python (inside the container):

```python
import envpool
import ula_envs  # registers QuadrupedWBC-v0/v2/v3 and QuadrupedPD-v1
env = envpool.make("QuadrupedWBC-v3", env_type="gymnasium", num_envs=4,
                   sim_config_path="/app/src/controller/config/robots/sim/envpool.toml")
```

Set a fixed `policy_random_seed` in the config for reproducible rollouts; the
default (`-1`) draws a random seed.

## How the build fits together

- **EnvPool 1.2.8** is used unmodified. Its C++ core is compiled from the
  submodule (`bazel/envpool.BUILD` replaces only its root BUILD file) and the
  official `envpool` wheel provides the Python side. The ULA environments are
  a separate extension module built against that core.
- **MuJoCo 3.11.0** is built from source once and shared by the environments
  and the simulator.
- Native dependencies are pinned in `MODULE.bazel`.

## Documentation

- Controller architecture: `docs/controller/docs/ARCHITECTURE.md`
- Method and evaluation protocol: `docs/controller/docs/ICRA_PAPER_REFERENCE.md`
- Evaluation harness: `evaluation/README.md`
- Training: `experiments/README.md`

## Data

Training output, checkpoints and evaluation results are not kept in git. They
go to the gitignored `data/` directory.

## Credits

Parts of the controller (rigid-body dynamics, WBC/WBIC and the convex MPC) are
derived from MIT's Cheetah-Software and keep their original notices.

## License

Copyright (C) 2026 Ömer Tarık Banuş. A license has not been chosen yet; until
then, all rights are reserved.
