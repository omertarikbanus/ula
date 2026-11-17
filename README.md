# ULA — Unified Learning Architecture

Quadruped locomotion that combines a learned policy with a model-based
whole-body controller: the policy (PPO) acts on body commands, stance forces,
footsteps, body height and gait cadence, while gait scheduling, footstep
planning and WBIC stay in the execution stack. This repository consolidates
what used to live in three repositories (`envpool` fork, `quadcontrol`,
`rtrobot`) into one tree.

## Layout

```
src/controller/   controller (formerly quadcontrol): WBC/WBIC, MPC, estimators,
                  supervisor, hardware drivers, configs, robot models. CMake.
src/rl_env/       the RL environment (QuadrupedWBC / QuadrupedPD) as EnvPool
                  C++ headers — source of truth, synced into third-party/envpool
src/training/     training / evaluation scripts (PPO via SB3, rsl_rl baseline)
evaluation/       disturbance-recovery evaluation harness and analysis
experiments/      training campaign launchers (run_*.sh)
third-party/      upstream code, unmodified:
                    envpool  (submodule, sail-sg/envpool @ f411fc2)
                    rtrobot  (submodule)
                    rsl_rl   (submodule, v1.0.2)
                    osqp, qpOASES, SOEM, JCQP, Goldfarb_Optimizer, ... (vendored)
patches/envpool/  the changes EnvPool needs to build the env (applied by `make setup`)
docker/           reference copy of the dev image's Dockerfile/entrypoint
docs/             controller docs, old fork notes, legacy agent notes
data/             training output, checkpoints, logs (gitignored)
```

## Quick start

The RL side builds and runs in the existing dev image `envpool:may`
(Bazel 6.5.0, MuJoCo 2.3.7 at `/root/mujoco`). The repository is mounted at
`/app` inside the container `ula-dev`. The controller builds natively on the host.

```bash
git submodule update --init      # once, after cloning
make docker-up                   # start ula-dev in the background
make setup                       # reset envpool to its pin, apply patches, sync src/rl_env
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

- Edit the env in `src/rl_env/` and rebuild with `make build install`
  (`build` re-syncs the headers first).
- `third-party/envpool` must stay pristine in git. To change an upstream EnvPool
  file, edit it in the submodule after `make setup`, then regenerate the patch:
  `git -C third-party/envpool diff > patches/envpool/0001-ula-quadruped-env.patch`
  (untracked synced headers are not part of the diff). `make setup` discards
  uncommitted changes in the submodule, so regenerate the patch first.

## Origin

Assembled from the `main` branches of the previous repositories: envpool fork
`c705dab` (upstream base `f411fc2`), quadcontrol `b611827`, rtrobot `d9d2e87`.
Their git history stays in those repositories. `PLAN.md` describes the migration
and the planned second pass.
