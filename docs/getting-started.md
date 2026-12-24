# Getting started

Build ULA from a fresh clone, watch the Go2 model walk, and play a trained policy.
After confirming the requirements below, run this from the repository root:

```bash
git submodule update --init
make docker-build
make docker-up
make run
make controller
```

`make run` installs the env wheel and prints observation `(105,)`, action `(25,)`,
and an `OK` line after 1,000 steps in each of four envs. `make controller` installs
`simulation` and `sim.sh` under `src/controller/bin`.

## Requirements

- Linux x86-64 with AVX and Docker. Access to the pinned `rtrobot` checkout is
  required; it is a separate project and ULA cannot build without it. A fresh
  public clone may need to arrange access before the submodule command can work.
- Use an X display with an accessible socket and Xauthority for the viewer.
  Headless operation does not require a display.
- `ula:dev` provides Bazel 9 via Bazelisk, Ubuntu 24.04 and Python 3.12 at `/opt/venv`.
  Build in `ula-dev`, where the repo is mounted at `/app`. The wheel uses EnvPool
  1.2.8 and its unmodified C++ checkout via the Bazel overlay. `MODULE.bazel` pins
  the shared MuJoCo 3.11.0 and the remaining dependencies.

## Watch the first walk

With an X display, open a container shell from the host and run the simulator:

```bash
make docker-exec
cd /app/src/controller/bin
./sim.sh -c $'[simulation]\nheadless = false\nexternal_force_enable = false\nrealtime = true'
```

The viewer opens, and the scripted supervisor stands, balances and walks
under model predictive control (MPC) before exiting at 15.5 s simulated time.
On a headless machine set `headless = true` and inspect
`src/controller/data/current/logs.csv` for supervisor state and motion.

## Play a trained policy

Put a trusted SB3 v0 checkpoint and matching normalization file in `data/checkpoint/`,
as `quadruped_ppo_model.zip` and `quadruped_ppo_model_vecnormalize.pkl`.
Check that the policy uses the current input semantics in [Policies](policies.md).
Inside the container, from `/app`:

```bash
cd /app
python3 src/training/rollout.py --env QuadrupedWBC-v0 \
  --config /app/src/controller/config/robots/sim/envpool.toml \
  --overlay $'[simulation]\nexternal_force_enable = false\n[logserver]\nenabled = false\n[rl_command_source]\npolicy_random_velocity_enabled = false\npolicy_base_velocity = [0.7,0,0]' \
  --policy data/checkpoint --steps 1000 --out data/checkpoint-walk.npz
```

Expect a `saved ...` line with the episode count and nonfinite observation/reward
counts (both should be zero). This command saves telemetry rather than opening a viewer.
For a v2/v3 checkpoint, change the env ID and pass its exact settings with `--env-kw`.
See [Evaluation](evaluation.md) to score the response.

## Run the tests

Run `make test` from the host repo root for the Bazel tests. For Python tests:

```bash
make docker-exec
cd /app
python3 -m pytest -q
```

Expect per-target Bazel results and a pytest pass/fail/skip summary. Some integration
tests need built artifacts or an explicit opt-in; see [Go2 robot](go2.md).
Use `make build`, `make install` and `make smoke` when iterating on the native env.
Inside `/app`, `bazel build --jobs=6 //...` builds all targets;
`bazel build -c dbg --jobs=6 //src/controller:simulation` builds a debug simulator.
Use the optimized build for real-time runs.

## Use EnvPool from Python

```python
import envpool
import ula_envs

env = envpool.make("QuadrupedWBC-v3", env_type="gymnasium", num_envs=4,
                   sim_config_path="/app/src/controller/config/robots/sim/envpool.toml")
```

## Common errors

- **Config or model not found:** run the native wrapper from `src/controller/bin`.
  EnvPool configs use absolute `/app` paths; keep the mount or supply matching paths.
- **No window:** check `DISPLAY`, the X socket and Xauthority, or stay headless.
- **Env import fails:** reinstall the built wheel inside `ula-dev`, then import `ula_envs`
  before creating a task. The wheel links system graphics libraries, including GLFW.
- **Permission denied on generated files:** the container runs as root; restore ownership
  of generated files on the mount before syncing or analyzing them.
- **Port in use:** see [evaluation concurrency](evaluation.md#commands-and-outputs).
- **Same training seed, different commands:** set `policy_random_seed` under
  `[rl_command_source]`. Its default `-1` uses `std::random_device`; a fixed seed is
  mixed with env and episode indices. Record separate force and sensor/truth noise settings.
