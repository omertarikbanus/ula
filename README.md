# ULA — Unified Learning Architecture

Quadruped locomotion that combines a learned policy with a model-based
whole-body controller: the policy (PPO) acts on body commands, stance forces,
footsteps, body height and gait cadence, while gait scheduling, footstep
planning and WBIC stay in the execution stack. This repository consolidates
what used to live in three repositories (`envpool` fork, `quadcontrol`,
`rtrobot`) into one tree.

## Layout

```
MODULE.bazel      Bazel 9 (bzlmod) build: MuJoCo 3.11, EnvPool core, deps
bazel/            BUILD files for the source checkouts used by MODULE.bazel
src/controller/   controller (formerly quadcontrol): WBC/WBIC, MPC, estimators,
                  supervisor, hardware drivers, configs, robot models. Bazel
                  libraries for the RL runtime; binaries still built by CMake.
src/rl_env/       the RL environments (QuadrupedWBC / QuadrupedPD): C++ headers,
                  the extension module and the `ula_envs` Python package
src/training/     training / evaluation scripts (PPO via SB3, rsl_rl baseline)
evaluation/       disturbance-recovery evaluation harness and analysis
experiments/      training campaign launchers (run_*.sh)
third-party/      upstream code:
                    envpool  (submodule, sail-sg/envpool v1.2.8, unmodified)
                    rtrobot  (submodule, unmodified)
                    rsl_rl   (submodule, v1.0.2)
                    osqp, qpOASES, SOEM, JCQP, Goldfarb_Optimizer, ... (vendored)
docker/           the dev image's Dockerfile
docs/             controller docs, old fork notes, legacy agent notes
data/             training output, checkpoints, logs (gitignored)
```

## Quick start

The RL side builds and runs in the dev image `ula:dev` (Ubuntu 24.04, Python
3.12 venv at `/opt/venv`, `envpool==1.2.8`, Bazel via bazelisk; the version is
pinned in `.bazelversion`). The repository is mounted at `/app` inside the
container `ula-dev`. The controller binaries still build natively on the host.

```bash
git submodule update --init      # once, after cloning
make docker-up                   # start ula-dev in the background
make run                         # build + install the env wheel, run the smoke test
make controller                  # host-native CMake build of rtrobot + controller
make train EXP=v1_ours           # run experiments/run_v1_ours.sh
make help                        # all targets
```

`make docker-run` opens an interactive throwaway container instead,
`make docker-exec` attaches a shell to `ula-dev`. The env wheel is installed
into the running container only, so after `make docker-up` run `make install`
(or `make run`) again.

Scripts are written for the container's working directory `/app`; paths such
as `./data/...` resolve to `data/` at the repository root.

## Working on the environment

- The environments are our own EnvPool extension (`//src/rl_env:wheel`, Python
  package `ula_envs`); EnvPool itself is the official `envpool` wheel. Code
  that creates them imports the package first, which registers the task ids:

  ```python
  import envpool
  import ula_envs  # noqa: F401
  env = envpool.make("QuadrupedWBC-v1", env_type="gymnasium", num_envs=4)
  ```

- Edit `src/rl_env/` (or the controller) and rebuild with `make build install`.
- `third-party/envpool` is used unmodified: Bazel reads its `envpool/core`
  headers and BUILD files (see `MODULE.bazel`). Bumping EnvPool means moving
  the submodule and syncing the archive pins in `MODULE.bazel`.

## Origin

Assembled from the `main` branches of the previous repositories: envpool fork
`c705dab` (upstream base `f411fc2`), quadcontrol `b611827`, rtrobot `d9d2e87`.
Their git history stays in those repositories. `PLAN.md` describes the migration;
the tag `pass1` reproduces the original setup (EnvPool f411fc2 patch overlay, MuJoCo 2.3.7).
