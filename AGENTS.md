# AGENTS.md

ULA combines a PPO locomotion policy with a C++ model-based controller for
MuJoCo and the Unitree Go2.

## Build and run

Build with Bazel in `ula-dev`, never on the host. The repository is mounted at
`/app`; use `--jobs=6` for a full build. `make run` builds, installs and smokes
the env wheel; `make controller`, `make go2`, `make test` and `make loopback`
build or exercise their respective targets. Use `make docker-exec` for a shell.
`make gpu-library`, `gpu-image` and `gpu-bundle` are for training on a GPU
(`src/rl_env/gpu/`, `src/training/gpu/`, see `docs/training.md`).
Import `ula_envs` before `envpool.make(...)`.

## Repository rules

- Work in `src/controller/` for C++ and hardware, `src/rl_env/` for the ULA
  environments, `src/training/` for PPO code and `evaluation/` for the harness.
- Do not modify `third-party/envpool`; it is a pinned upstream submodule.
  Changes to `rtrobot` are made in its own repository and pushed only with
  owner approval. Do not make local edits in the ULA submodule.
- Never commit data, checkpoints, results, logs or generated files. Put them
  in gitignored `data/`; any legacy reference workspace is read-only.
- Keep comments factual and paths relative to the repository layout.
- Never change or remove someone else's copyright notice. List code taken from
  elsewhere in `THIRD_PARTY_NOTICES.md` with its license.
- Do not edit `README.md` unless asked. Keep operational docs in `docs/`
  and update the relevant page instead of adding plan or status files.
- Name policy runs `pi_<family>_<version>` and define them in
  `docs/policies.md`; use `YYMMDD_<campaign>_[<variant>_]s<seed>` for other runs.
  Pass `--purpose` and keep `RUN.md` in the run directory.

## Documentation

Start at `docs/README.md`. Build: `docs/getting-started.md`. Implementation:
`docs/controller.md`, `docs/environments.md`. Operations: `docs/training.md`,
`docs/truba.md`, `docs/evaluation.md`, `docs/go2.md`. Research: `docs/paper.md`
and `docs/policies.md`. Update `docs/open-issues.md` when you find or fix an issue.
