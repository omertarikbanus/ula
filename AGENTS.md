# AGENTS.md

ULA (Unified Learning Architecture) is a quadruped locomotion stack: a learned
PPO policy (body commands, stance forces, footsteps, body height, gait cadence)
on top of a model-based whole-body controller (gait scheduling, footstep
planning, WBIC), plus the environments and evaluation harness for the research.

## Layout

```
src/controller/   controller (formerly quadcontrol): WBC/WBIC, MPC, estimators,
                  supervisor, hardware drivers, configs, Go2 models
src/rl_env/       QuadrupedWBC-v0/v1 and QuadrupedPD-v1 envs (C++/pybind11) and
                  the `ula_envs` package
src/training/     PPO training and evaluation scripts (SB3, rsl_rl baseline)
evaluation/       disturbance-recovery harness, analysis and figure scripts
experiments/      train.sh, the one generic training launcher
bazel/            BUILD files for the source checkouts used by MODULE.bazel
third-party/      submodules (envpool, rtrobot, rsl_rl) and vendored libs
docker/           the dev image Dockerfile
docs/             controller docs, research records, legacy notes
data/             training output, checkpoints, logs (gitignored)
```

## Build and run

Everything builds and runs in the dev container `ula-dev` (image `ula:dev`,
Ubuntu 24.04, Python 3.12 venv at `/opt/venv`, Bazel 9 via bazelisk); the repo
is mounted at `/app`. Bazel only runs in the container.

```bash
make docker-up      # start ula-dev
make docker-exec    # shell in the container
make build          # bazel build //src/rl_env:wheel
make install        # pip-install the wheel into /opt/venv
make smoke          # run src/training/env_step.py
make run            # build + install + smoke
make controller     # bazel build simulation/robot + install into src/controller/bin
make test           # bazel test //...
make train NAME=<run> ARGS="[train.py args]"
```

Use `--jobs=6` for full Bazel builds (`bazel build --jobs=6 //...`). The
environment registers with EnvPool 1.2.8: `import ula_envs` before
`envpool.make(...)`. Training output goes to `data/<run>/` (gitignored).

## Rules for agents

- Do not modify `third-party/envpool`: it is a pinned upstream submodule,
  consumed unmodified, and our environment code lives in `src/rl_env/`.
  `third-party/rtrobot` is the owner's own repository: changes to it are made
  and reviewed in that repository (on a branch, pushed only with the owner's
  approval), never as local edits in the ula tree. The submodule currently
  points at the fix branch `fix/logentry-refcount-race`.
- Never commit data, checkpoints, results, logs or generated files. They belong
  in the gitignored `data/`, or in the old workspace `~/quadruped_ws` (which is
  read-only for this repo).
- Keep the tree clean: no dead vendored libraries, generated docs or OS clutter.
- Do not edit `README.md` or `PLAN.md` unless the task asks for it.
- Build with Bazel in the container, not on the host; CMake is gone.
- Every run: name a policy `pi_<family>_<version>` and define it in
  `experiments/POLICIES.md`; other runs `YYMMDD_<campaign>_[<variant>_]s<seed>`.
  Pass `--purpose`; the record is `RUN.md` in the run directory
  (`experiments/README.md`).
- Keep comments factual and paths relative to the repository layout above.

## Docs

- Controller architecture: `docs/controller/docs/ARCHITECTURE.md`
- Paper-facing method and protocol: `docs/controller/docs/ICRA_PAPER_REFERENCE.md`
- Evaluation harness: `evaluation/README.md`
- Training: `experiments/README.md`
- Training on the TRUBA cluster: `docs/truba.md`
- Parallel mode (learn while the next rollout simulates): `docs/PARALLEL_MODE.md`
- Open issues with proof and the todo list (living docs; update them when you
  find or fix something): `docs/memory/OPEN_ISSUES.md`, `docs/memory/todo.md`
- Older notes, campaign scripts and research records: git tag `pass1`
