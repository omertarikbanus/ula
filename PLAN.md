# ULA — status and open items

## Pass 1 (tag `pass1`)

The three repositories (EnvPool fork, quadcontrol, rtrobot) assembled into one
tree with their original build: Bazel 6.5 with a patched EnvPool f411fc2, the
env on MuJoCo 2.3.7 in the image `envpool:may`, the controller built with CMake
on the host (MuJoCo 3.4.1). Rollouts of QuadrupedWBC-v0/v1 and QuadrupedPD-v1
are bitwise identical to the old repositories. Plan and verification:
`docs/archive/PLAN-pass1.md`. Note: on this host the pass-1 CMake controller
crashes at startup unless built with ASan (`MdlLegController::init`), so Kim
runs at `pass1` need `-DDEBUG_ASAN=ON`.

## Pass 2 (current)

- Bazel 9 with bzlmod for everything; CMake removed.
- EnvPool v1.2.8 consumed unmodified; the environments are the separate
  `ula_envs` extension and package (`src/rl_env`).
- MuJoCo 3.11.0 built from source for the env and the simulator.
- Dev image `ula:dev` (Ubuntu 24.04, Python 3.12).
- Fixes found on the way: a double free in rtrobot's log server at env
  teardown (worked around in `RLPipelineRuntime::shutdown()`, fixed in rtrobot
  on a branch), a one-element over-read of `qvel`/`qacc` in `MdlSimDriver`, the
  per-file `EIGEN_DONT_VECTORIZE` ODR violation, qpOASES missing its `LINUX`
  define, `QuadrupedKinematics::forwardKinematics` returning hip-relative
  positions (its test was compiled without asserts), QuadrupedPD timeouts
  counted as falls by the SB3 adapter, the harness skipping the simulator
  lock for Kim runs.
- No data in git: results and records live in `data/` or the old workspace.

Verification against `pass1` (statistical; the physics engine changed):

| Check | pass1 | pass 2 |
|---|---|---|
| Ours, `v1_ours_add_stage3`, 100 episodes, fixed command seed | 783.4 ± 112.9, 13 falls | 761.6 ± 151.7, 19 falls |
| Rudin `model_500.pt`, 4 push cases | 3 survive, fwd 47.46 N·s falls at 1.67 s | same outcomes, metrics within 0.2° |
| Kim, headless, 7 scenario/seed pairs | 2 falls | the same 2 falls, distances within 0.04 m |

Rollouts are bitwise reproducible run to run once the command seed is fixed
(`policy_random_seed`; the default `-1` seeds from `std::random_device`).
ASan/UBSan runs of the env, the simulator and the tests are clean apart from
third-party UBSan notes.

### Against the ICRA paper and the MSc thesis

Pass 2 re-evaluated the paper's checkpoints (read in place from the old
workspace) with 10 episodes per cell; the paper used 100.

| Grid survival, 60 cells | pass 2 | paper |
|---|---|---|
| Ours (epsilon seeds 0-2) | 79.56 ± 1.77 | 77.29 ± 1.15 |
| Rudin (`rudin_add_height` seeds 1-3) | 54.06 ± 5.83 | 54.01 ± 5.55 |
| MPC+WBIC | 49.33 | 50.35 |

c50 agrees within about 0.3 m/s per direction (the lateral gains of Ours over
MPC+WBIC: left 2.50 → 4.25, right 2.30 → 4.17 m/s; paper 2.26 → 4.19,
1.96 → 3.80). Ours is 2.3 pp higher per cell on the same seeds, a small shift
attributed to MuJoCo 3.11. MPC+WBIC force-pulse J50 (thesis grid, 4-72 N·s)
matches the thesis in fwd/left/right/up/down (overlapping 95% intervals,
e.g. fwd 44.0 vs 43.3 N·s); backward is higher (61.5 vs 49.2 N·s) — the thesis
used a body-height survival band and an older controller. The thesis policy
(46-dim observation) cannot run on the current env. Nominal gait: MPC+WBIC
0.76 m/s, CoT 0.45 (thesis 0.81 m/s, 0.41); Ours CoT 0.97 (paper 0.95).

Training pipeline: the epsilon recipe (seed 0, `envpool_train_ramp123.toml`)
trained on pass 2 for 5M transitions follows the paper's curve (last 10
rollouts: episode length 597 vs 586, timeout fraction 0.252 vs 0.247), and its
5M checkpoint reaches 53.2% grid survival against 55.2% for the paper's
`ckpt_5000960` on the same stack. Throughput on the 6-core laptop: 2.3k
steps/s (the paper's workstation: 7.4k).

## Open items

- The rtrobot fix stays on the local branch `fix/logentry-refcount-race`
  (`d2b266a`) by choice; a clone on another machine needs the submodule URL
  pointed at this copy, or the branch pushed.
- The installed wheel assumes the repository at `/app`: the env's default
  `sim_config_path` and the model paths in the sim TOMLs are absolute.
- The env extension links GLFW (MdlSimDriver calls GLFW outside the
  `MDL_SIM_OSMESA` guards), so importing `ula_envs` needs `libglfw`. GLFW,
  OSMesa and GL come from the system, not from Bazel.
- `QuadrupedKinematics::inverseKinematics`: the reachability guard is dead code
  and the abduction branch is chosen by the sign of `alpha`, which picks the
  mirrored solution near the hip plane. Only the dormant `MdlLegControl` /
  `MdlDrawSquare` use it.
- `evaluation/plot.py`: `KNOWN_TAG_KEYS` maps archived result tags to retired
  controller keys, so plotting historical runs needs a mapping rule.
- `src/training/common/evaluation.py`: SB3's `mean_reward` disagrees with the
  per-episode loop printed next to it (pre-existing).
- `train.py --recipe unitree` now uses the registered horizon of
  QuadrupedPD-v1 (1001) instead of 2000.
- The image still installs `gym`/`shimmy`; nothing in the repo imports `gym`.
- pybind11 is 3.0.3 in our build and 3.1.0 in the EnvPool wheel (no shared
  types, so no conflict today).
- The dev container runs as root (by choice), so build outputs on the host are
  root-owned.
