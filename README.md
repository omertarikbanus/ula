# ULA — Unified Learning Architecture

Quadruped locomotion that combines a learned policy with a model-based
whole-body controller: the policy (PPO) acts on body commands, stance forces,
footsteps, body height and gait cadence, while gait scheduling, footstep
planning and WBIC stay in the execution stack. The repository holds the
controller, the RL environments, training and the evaluation harness.

## Layout

```
src/controller/   controller (formerly quadcontrol): WBC/WBIC, MPC, estimators,
                  supervisor, hardware drivers, configs, robot models
src/rl_env/       QuadrupedWBC-v0/v1 and QuadrupedPD-v1 (C++ EnvPool envs, pybind11)
                  and the ula_envs Python package that registers them
src/training/     training and evaluation scripts (PPO via SB3, rsl_rl baseline)
evaluation/       disturbance-recovery evaluation harness and figure scripts
experiments/      train.sh, the training launcher (archive/: old campaign scripts)
bazel/            BUILD files for the source checkouts used by MODULE.bazel
third-party/      envpool, rtrobot, rsl_rl (git submodules) and vendored
                  Goldfarb_Optimizer, JCQP, osqp, qpOASES
docker/           Dockerfile of the dev image
docs/             controller docs and research records, legacy notes
data/             training output, checkpoints, logs, evaluation results (gitignored)
```

## Build and run

Everything builds with Bazel 9 (bzlmod) in the dev container `ula-dev`
(image `ula:dev`: Ubuntu 24.04, Python 3.12 venv at `/opt/venv`, bazelisk).
The repository is mounted at `/app` inside the container.

```bash
git submodule update --init      # once, after cloning
make docker-build                # build the ula:dev image (once)
make docker-up                   # start ula-dev in the background
make run                         # build + install the ula_envs wheel, run the smoke test
make controller                  # build simulation/robot, install into src/controller/bin
make test                        # bazel test //...
make train NAME=<run> ARGS="..." # train, output in data/<run>/ (see experiments/README.md)
make help                        # all targets
```

`make docker-exec` opens a shell in the container; `make docker-run` starts a
throwaway interactive one. The wheel is installed into the running container
only, so run `make install` again after `make docker-up`. The `simulation`
binary also runs on the host (same OS): run `./sim.sh` from `src/controller/bin`
(the wrapper resolves `../config` and `./simulation` from the current directory).

Using the environments:

```python
import envpool
import ula_envs  # noqa: F401  registers QuadrupedWBC-v0/v1 and QuadrupedPD-v1
env = envpool.make("QuadrupedWBC-v1", env_type="gymnasium", num_envs=4,
                   sim_config_path="/app/src/controller/config/robots/sim/envpool.toml")
```

The env's `verbose` option prints reset and fall diagnostics. The default
configs draw the command with `policy_random_seed = -1` (from
`std::random_device`); set a fixed seed in the config for reproducible
rollouts.

## How the build is put together

- **EnvPool** (`third-party/envpool`, v1.2.8) is used unmodified. Its C++ core
  is a plain source tree in Bazel (`bazel/envpool.BUILD` replaces only its root
  BUILD file); at runtime the official `envpool==1.2.8` wheel provides the
  Python side. Our environments are a separate extension module
  (`ula_envs._quadruped`) built against that core, so nothing is patched.
- **MuJoCo 3.11.0** is built from source once for the whole graph (the env and
  the simulator), with EnvPool's BUILD file and patches. It is compiled with
  AVX, so the binaries need an AVX-capable x86-64 CPU.
- **Native dependencies** (`MODULE.bazel`) are pinned exactly as in EnvPool's
  `envpool/workspace0.bzl`, plus abseil, Eigen, pybind11 and rules_python from
  the Bazel Central Registry. rtrobot is built from its submodule via
  `bazel/rtrobot.BUILD`.
- Eigen runs without vectorization everywhere (`.bazelrc`), as the controller
  always has.

Upgrading EnvPool: move the submodule to the new tag, update the `envpool==`
pin in `docker/Dockerfile` and `src/rl_env/BUILD.bazel`, copy the changed
archive pins from its `envpool/workspace0.bzl` into `MODULE.bazel`, check the
`config_setting`s in `bazel/envpool.BUILD` against its root BUILD file, then
rebuild and run the tests and a rollout comparison.

## Data

No data is kept in git. Training output, checkpoints and evaluation results go
to the gitignored `data/` (the evaluation harness writes to
`data/evaluation/`, see `evaluation/README.md`). Earlier results, checkpoints
and the ICRA analysis record stay in the previous workspace
(`~/quadruped_ws`).

## History

The repository was assembled from three repositories: the EnvPool fork with the
environment and training scripts, `quadcontrol` (the controller) and `rtrobot`.
The tag `pass1` is that code in the original build (Bazel 6.5 with a patched
EnvPool, MuJoCo 2.3.7 for the env, the controller built with CMake), verified
bitwise-identical to the old repositories; use it to reproduce earlier results
exactly. `PLAN.md` describes the current state and open items.
