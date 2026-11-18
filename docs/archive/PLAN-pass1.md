# ULA — Pass 1 plan (historical; superseded by pass 2, see ../../PLAN.md)

ULA = Unified Learning Architecture. A new monorepo at `~/ula` that consolidates the
quadruped RL + whole-body-control algorithm, currently spread over three repos in
`~/quadruped_ws`. **`~/quadruped_ws` is preserved as is: copy from it, never move or edit.**

Pass 1 goal: the new repo builds the env wheel, trains, and evaluates with the same
results as the old workspace. Clean-ups go to pass 2 (see end).

## Sources (in ~/quadruped_ws)

| Source | Origin | What it is |
|---|---|---|
| `envpool/` | fork `omertarikbanus/envpool`, upstream `sail-sg/envpool`, branched at `f411fc26c8999ba5b9c39974344903b164486d1a` | ~4k-line diff in 24 files: the quadruped env + Bazel glue. Also 1.5 GB `data/`, `run_v*.sh`, `examples/train.py` etc. |
| `quadcontrol/` | `omertarikbanus/quadcontrol` (HEAD `7935134`) | User's controller (derived from Cheetah-Software, deeply modified → treated as own code). CMake + partial Bazel. Vendored libs in `third-party/` (no submodules). |
| `rtrobot/` | `omertarikbanus/rtrobot` (HEAD `d9d2e87`), mostly by Uluc Saranli | Kept original. Provides `rtcore`, `rtclient`. |

Coupling today: envpool `WORKSPACE` has `local_repository(quadcontrol, path="../quadcontrol")`
and `rtrobot` at `../rtrobot`; `envpool/mujoco/BUILD` depends on `@quadcontrol//:quadcontrol_rl`,
`@rtrobot//:rtcore`, `@rtrobot//:rtclient`. quadcontrol CMake locates rtrobot via `RTROBOT_DIR`.
The container mounts `~/quadruped_ws` as `/app`; ~80 files hardcode `/app/quadcontrol/...`,
`/app/envpool/...` or `../quadcontrol`.

## Decisions (made)

- Name: `ula`. Location: `~/ula`.
- Third-party: git submodules, pinned, unmodified.
- Git history: fresh start (old repos stay as archive).
- envpool: pristine upstream + patch overlay; user's env code lives in `src/`.
- Build: Bazel (Bazel 6.5.0 from the image → keep `WORKSPACE`, no bzlmod yet).
- Data/checkpoints: gitignored, external storage; only configs/scripts in git.
- Docker: reuse existing image `envpool:may`; no new image in pass 1.

## Pass-1 simplifications

- Only `envpool` and `rtrobot` become submodules. quadcontrol's vendored libs
  (osqp, qpOASES, SOEM, unitree_sdk2, unitree_mujoco, foxglove-sdk, inih, JCQP,
  Goldfarb_Optimizer, ParamHandler, lord_imu, vectornav) are **copied as-is** into
  `third-party/`; converting them to submodules is pass 2.
- quadcontrol's existing CMake build is kept working (hardware); Bazel builds the RL path,
  exactly as today. Full Bazel unification is pass 2.
- envpool integration = "Phase A": the env still compiles inside envpool's tree.
  `make setup` applies the patch and syncs `src/rl_env/` into the submodule.
- Paths: mount `~/ula` as `/app` in the container and rewrite old paths with a
  mechanical mapping (below). A `ULA_ROOT` paths module is pass 2.

## Target layout

```
ula/
  Makefile  README.md  PLAN.md  .gitignore  .gitmodules
  WORKSPACE  BUILD.bazel  .bazelversion (6.5.0)      # only if needed in pass 1
  src/
    controller/   # quadcontrol tree minus third-party/, build artefacts, results
    rl_env/       # quadruped_wbc.h quadruped_pd.h quadruped_domain_rand.h
                  # mbc_interface.h wbc_logger.h mujoco_env.h (+ registration snippets)
    training/     # envpool/examples: train.py eval.py eval_unitree.py train_unitree.py
                  # env_step.py probe_*.py common/ tests/
  third-party/
    envpool/      # submodule sail-sg/envpool @ f411fc26
    rtrobot/      # submodule omertarikbanus/rtrobot @ d9d2e87
    osqp/ qpOASES/ SOEM/ ...   # copied from quadcontrol/third-party
  patches/envpool/0001-ula-env.patch
  experiments/    # run_v*.sh, run_gamma*.sh etc. (path-rewritten)
  evaluation/     # quadcontrol/evaluations code only (no results/logs)
  docs/           # Notes.MD, training/*.md, quadcontrol doc/docs, CLAUDE.md/agents.md merged
  data/           # gitignored
```

Path mapping for the rewrite (container side, `/app` = `~/ula`):

| Old | New |
|---|---|
| `/app/quadcontrol/evaluations` | `/app/evaluation` |
| `/app/quadcontrol/third-party` | `/app/third-party` |
| `/app/quadcontrol` | `/app/src/controller` |
| `/app/envpool/examples` | `/app/src/training` |
| `/app/envpool/data` and `./data` (relative, run from envpool) | `/app/data` |
| `/app/envpool` | `/app/third-party/envpool` |
| `/app/rtrobot` | `/app/third-party/rtrobot` |
| `../quadcontrol` (envpool WORKSPACE) | `../../src/controller` |
| `../rtrobot` (envpool WORKSPACE) | `../rtrobot` (unchanged: sibling in third-party) |

Apply longest prefix first. Review every hit; skip `data/`, `bazel-*`, `build*/`,
`results/`, tb logs.

## Steps

1. **Skeleton.** `mkdir ~/ula && git init`; `.gitignore`: `data/`, `bazel-*`, `build/`,
   `bin/`, `lib/` (check quadcontrol doesn't need tracked `lib/`), `dist/`, `*.whl`,
   `__pycache__/`, `MUJOCO_LOG.TXT`, `*.egg-info`.
2. **Submodules.**
   `git submodule add https://github.com/sail-sg/envpool third-party/envpool` → checkout `f411fc26`.
   `git submodule add git@github.com:omertarikbanus/rtrobot.git third-party/rtrobot` → checkout `d9d2e87`.
3. **Patch.** In `~/quadruped_ws/envpool` (read-only use):
   `git diff f411fc26 HEAD -- . ':!data' ':!examples' ':!run_*.sh' ':!training' ':!*.md' ':!*.MD' ':!*.json'`
   and inspect; keep the build/registration/core changes (WORKSPACE, envpool/BUILD,
   core/py_envpool.h, entry.py, mujoco/BUILD, gym/__init__.py, gym/registration.py,
   gym/mujoco_envpool.cc, workspace0.bzl, third_party/mujoco/mujoco.BUILD, pip
   requirements, setup.cfg, Makefile only if needed). Exclude the files that move to
   `src/rl_env`. Decide on deleted upstream files (humanoid.h, align/deterministic
   tests): keep the deletions in the patch only if the build requires it.
   Note: the fork's diff includes uncommitted state? Check `git status` and
   include working-tree changes if the current build relies on them.
4. **Copy code.** rsync with excludes (`build*`, `bin`, `lib`, `__pycache__`, `data`,
   `results`, `logs`, `*.mp4`, `bazel-*`):
   quadcontrol → `src/controller` (then move `src/controller/third-party/*` → `third-party/`
   and fix the third-party path in quadcontrol's `CMakeLists.txt`,
   `third-party/CMakeLists.txt` and any BUILD/WORKSPACE refs);
   env headers → `src/rl_env`; examples → `src/training`; evaluations code → `evaluation`;
   run scripts → `experiments`.
5. **Rewrite paths** with the mapping table. Also rename container `envpool-dev` →
   `ula-dev` in run scripts. Fix `cd /app/envpool && python3 examples/train.py` →
   `cd /app && python3 src/training/train.py`.
6. **Makefile** (below).
7. **Build & verify** (below). Commit as the initial commit only after it works.

## Makefile (pass 1)

Variables: `IMAGE ?= envpool:may`, `CONTAINER_NAME ?= ula-dev`, `ENVPOOL = third-party/envpool`,
`BAZEL_VERSION = 6.5.0`, `DOCKER_GPU_FLAGS ?=` (same commented default as before),
Jupyter vars as before.

Targets (each with a `## description` for `help`):

- `help` — same grep/awk help as the old Makefile.
- `setup` — `git submodule update --init`; reset `$(ENVPOOL)` to pinned commit
  (`git -C $(ENVPOOL) checkout -- . && git -C $(ENVPOOL) clean -fd`), `git apply`
  `patches/envpool/*.patch`, rsync `src/rl_env/` → `$(ENVPOOL)/envpool/mujoco/gym/`
  (and `mbc_interface.h`, `wbc_logger.h` → `$(ENVPOOL)/envpool/mujoco/`). Idempotent.
- `build` — inside container: `cd $(ENVPOOL) && USE_BAZEL_VERSION=6.5.0 bazel run
  --config=release //:setup -- bdist_wheel > /app/data/build.log`. Depends on `setup`
  (sync step only, so edits in `src/rl_env` are picked up).
- `install` — find wheel by python tag/platform (logic from old `run`), pip install.
- `smoke` — `python3 src/training/env_step.py`.
- `run` — `build install smoke` with the old timing output (keeps the old habit).
- `train` — `EXP=<name>`: `bash experiments/run_$(EXP).sh`.
- `controller` — CMake build of `src/controller` (as quadcontrol did today), with
  `RTROBOT_DIR=/app/third-party/rtrobot`; builds rtrobot first if needed.
- Docker: `docker-run` (mount `$(CURDIR)` at `/app`, `~/.cache`, `/` at `/host`, X11,
  `--shm-size=4gb`, `zsh`, image `$(IMAGE)`), `docker-exec`, `docker-exec-run`,
  `docker-run-jupyter`, `docker-up-jupyter`, `docker-stop`, `docker-rm`, `docker-logs`
  — copied from the old Makefile with the new names.
- Targets that need the container (`build install smoke train controller`) run via
  `docker exec $(CONTAINER_NAME) bash -lc ...` when invoked on the host; detect with
  `/.dockerenv` so they also work from inside the container.
- Dropped: upstream lint/doc/release/docker-ci targets (still in the submodule's own
  Makefile), `custom-t` (hardcoded wheel name), `docker-run-mac` (broken).

## Verification

1. `make setup` twice in a row → no errors, `git -C third-party/envpool status` shows
   only the patch + synced files.
2. `make docker-run`, then `make run` → wheel builds, installs, `env_step.py` runs.
   Note: the old `envpool-dev` container mounts `quadruped_ws` and pip-installs its own
   wheel into the same image instance only if it's the same container — new container
   `ula-dev` is separate, so both can coexist.
3. Pick one existing checkpoint from `~/quadruped_ws/envpool/data` (copy to `~/ula/data`)
   and run the same eval (e.g. `final_eval.py` / `j50.py`) in old and new setups →
   identical metrics (same seed).
4. Short training run (e.g. 100k steps) completes and writes to `/app/data`.
5. `make controller` builds the hardware/sim controller via CMake.
6. Then: initial commit, create remote `omertarikbanus/ula` (ask user before pushing).

## Pass 2 (later, not now)

- Out-of-tree env: `src/rl_env` as own pybind Bazel target on `@envpool//envpool/core`;
  patch shrinks to `py_envpool.h` change or disappears.
- Convert vendored libs to pinned submodules (audit versions/local mods first; Cheetah-
  derived libs without upstream go to `src/`).
- Full Bazel unification (port quadcontrol CMake), consider bzlmod with newer Bazel.
- `ULA_ROOT` paths module instead of hardcoded `/app/...`.
- `experiments/` as configs + one launcher instead of per-run shell scripts.
- Own Docker image (`ula:<tag>`) derived from `envpool:may`.

## Pass 1 status (done, tag `pass1`)

Verified against a reference build of the old repos' `main` branches (same image `envpool:may`):

- Rollouts with a fixed command seed (`policy_random_seed = 12345`; the default `-1` seeds from
  `std::random_device`), 4 envs x 2000 steps, seeded random actions: `QuadrupedWBC-v0`,
  `QuadrupedWBC-v1` and `QuadrupedPD-v1` are **bitwise identical** to the old wheel.
  The Goldfarb QP sources must stay compiled inside `@quadcontrol//:quadcontrol_rl`: compiling them
  in a separate library changed WBC rollouts numerically (link/object layout sensitivity — worth an
  ODR / static-init / uninitialized-read check in pass 2).
- Checkpoint eval (`v1_ours_add_stage3`, 100 episodes), Rudin `model_500.pt` push cases, a 100k-step
  training smoke run, `unitree_recipe_check.py` and `test_icra_record_consistency.py` pass.
- `make controller` builds natively on the host (host MuJoCo 3.4.1, as before).

Pass 2 (Bazel 9 + bzlmod, EnvPool 1.2.8 consumed unmodified, out-of-tree env, MuJoCo 3.11
everywhere, image `ula:dev`, CMake removed) replaces the patch overlay; use `pass1` to reproduce
the paper setup exactly.
