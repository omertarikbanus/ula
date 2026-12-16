# Estimator Observations Pilot: Implementation Plan

> **Implementers (opencode):** load the `karpathy-guidelines` skill. Write the
> least code that meets each task. Add no options, abstractions or tests beyond
> what a task names. Tick the boxes as you go.

**Goal:** Train and evaluate the eight pilot conditions of the design.

**Architecture:** One new environment id, `QuadrupedWBC-v2`. It has today's 54
inputs plus 39 extension inputs; each extension block is zero unless the run
turns it on. The estimator runs inside `MdlWBIC` as ported, and the environment
reads its outputs through getters. Training and evaluation pass two run
settings, `obs_blocks` and `contact_flags`.

**Stack:** C++/Eigen controller and environment, EnvPool 1.2.8, MuJoCo 3.11,
SB3 PPO, Bazel in `ula-dev`.

**Spec:** `docs/controller/docs/ESTIMATOR_OBSERVATIONS_DESIGN.md`

## Requirements

- **R1 Foot model.** The default foot model is the committed (HEAD) one. The
  uncommitted sphere-foot change runs only with `sphere_foot = true`.
- **R2 Inputs.** `QuadrupedWBC-v2` has 93 inputs, in this order:
  - v0's 54 inputs;
  - estimated foot forces (12);
  - estimated body force (3);
  - measured joint torques (12);
  - true foot forces (12).

  Forces are in the body frame. Blocks a run does not use are exactly 0.
- **R3 Contact flags.** Inputs 34–37 come from `schedule`, `none`, `estimate`
  or `truth`.
- **R4 Estimator.** v2 always runs the momentum observer, and runs the stacked
  force solve only when `est_foot` or `est_body` is observed (the overlay
  appends `contact_consistent_stacked_solve_enable = false` otherwise). The
  stacked solve uses an exact-cutoff pseudo-inverse (eigen of AᵀA in double,
  σ > 0.001 as before) instead of JacobiSVD: 6x faster, estimates within
  0.03 N (`docs/memory/OPEN_ISSUES.md`). The estimator never changes control.
- **R5 Estimated contact.** A per-leg force is solved from the observer's leg
  rows. Contact is decided by a threshold with hysteresis, calibrated once
  before any training.
- **R6 Settings.** Training records the run settings in the run's manifest, and
  evaluation reads them from there.
- **R7 Runs.** Eight conditions, each with Epsilon's recipe, seed 0 and 85 M
  steps. The G0 gate runs after B. Every condition gets the ICRA sweep.

## Global constraints

- Keep every existing uncommitted change. Never stash or revert the working
  tree.
- Commit only when the owner asks.
- Leave these unchanged:
  - rewards, the training recipe and the actions;
  - the estimator's math;
  - `export_deploy_policy.py`, `asymmetric_policy.py` and `_obs_adapter.py`;
  - `EnvDebugFrame`, which already truncates to 54 safely;
  - the actor sizing in `train.py`, which already uses the full observation
    width for v2.

## Shared tool: `src/training/rollout.py`

`rollout.py` runs an environment and saves `obs`, `rew` and every `info:` key
to a `.npz` file. Arguments:

- **Environment:** `--env`, `--config` (sim TOML), `--overlay` (TOML text),
  `--env-kw key=value`.
- **Run size:** `--envs` and `--steps`.
- **Policy:** `--policy <dir>`, an SB3 checkpoint. It is fed the first 54
  inputs, as `_make_env` does with `ObsWidthAdapter`. Without it, actions are
  zero.
- **Output:** `--out`.
- **Compare mode:** `--compare a.npz b.npz [--cols 0:54]` prints the maximum
  |Δ| per array.

Start from the pattern in `data/pass2_verify/scripts/rollout.py`. Runs are
bitwise reproducible only with a fixed command seed, so always pass
`--overlay "[rl_command_source]\npolicy_random_seed = 7"`.

---

### Task 1: Foot-model switch, defaulting to HEAD

**Files:**
- `src/controller/include/dynamics/ParseURDFtoQuadruped.h`
- `src/controller/include/dynamics/Quadruped.h` and `src/controller/src/dynamics/Quadruped.cpp`
- `src/controller/src/controllers/LegController.cpp`
- `src/controller/src/modules/MdlLegController.cc` and `src/controller/src/modules/MdlStateEstimator.cc` (both read `[simulation] urdf_path`)
- `src/controller/config/robots/sim/envpool.toml` (document the key)
- `src/training/rollout.py`

- [x] Add the boolean `[simulation] sphere_foot`, default `false`. Pass it to
  `ParseURDFtoQuadruped` as a trailing `bool sphere_foot = false` argument and
  store it in `Quadruped::_sphereFoot`.
  - **Off (HEAD behaviour):** `_kneeLinkLength = -foot_z + _footRadius`,
    `model._footRadius = 0`, and no `down` offset in
    `computeLegJacobianAndPosition`.
  - **On:** today's uncommitted behaviour.
- [x] Write `rollout.py`.
- [x] Copy Epsilon seed 0 into the repo, because the container only sees the
  repo. Copy the final `quadruped_ppo_model.zip` and its `_vecnormalize.pkl`
  from `~/quadruped_ws/envpool/data/epsilon_s0/` to `data/epsilon_s0/`.
- [x] Record the HEAD reference:
  - `git worktree add data/tmp/ula_head HEAD`.
  - Copy the `third-party/` submodule checkouts into the worktree. They match
    HEAD.
  - Build the worktree's wheel and install it.
  - Record `head.npz`: env `QuadrupedWBC-v0`, config `envpool_train_ramp123.toml`,
    policy `data/epsilon_s0`, 4 envs, 3000 steps. That is three episodes per
    env, with the ramp's first-stage kicks (up to 1 m/s).
  - Reinstall the working tree's wheel.

**Done when:**
- The working tree, with the default config, reproduces `head.npz` exactly:
  maximum |Δ| = 0 for `obs` and `rew`.
- `make test` gives the same results as before: the known Mdot check fails and
  nothing else does.

### Task 2: Signals and `QuadrupedWBC-v2`

**Files:**
- `WBIC.hpp` and `WBC_Ctrl.hpp`
- `MdlWBIC.hh/.cc`
- `MdlSimDriver.hh/.cc`, `SimHW.cc` and `RLPipelineRuntime.hh/.cc`
- `src/rl_env/quadruped_wbc.h`
- `src/rl_env/ula_envs/registration.py`

**Interfaces produced.** All vectors are in the world frame, in N or N·m, with
legs in controller order.

**`MdlWBIC` getters:**
- `std::array<float,12> distFootForce()`
- `std::array<float,3> distBodyForce()`, the 0.3 s mean
- `std::array<float,12> distLegForce()`. For leg i it solves J_iᵀ f_i = τ_d[6+3i : 9+3i], where
  J_i = `_model._Jc[_footIndicesGC[i]].block(0, 6+3i, 3, 3)` and τ_d is
  WBIC's `tau_del`, exposed through a new accessor.
- `std::array<float,12> measuredTorque()`, the τ already read in
  `_updateDisturbanceEstimate`.

**Runtime:** `RLPipelineRuntime::footContactForces()` returns
`std::array<float,12>`, the ground's force on each foot. It is computed with
`mj_contactForce`, with the sign handled as in `baseContactForceNorm`. Map
geoms to legs as `MdlSimDriver::footContactState` does: `go2/foot_k` is leg
k−1, which is FR, FL, HR, HL, the controller's order.

**Environment spec keys:**
- `extended_observations` (bool, default `false`);
- `obs_blocks` (string, default `""`): a comma list from `est_foot`,
  `est_body`, `torque` and `true_foot`;
- `contact_flags` (string, default `"schedule"`);
- `contact_est_on_n` and `contact_est_off_n` (floats; Task 3 sets their
  defaults).

**Info keys:**
- `info:leg_force_est` (12)
- `info:contact_true` (4), from `footContactState(1.0f)`

**Steps:**

- [x] Add the accessors and getters.
- [x] With `extended_observations`, the observation is 93 wide. After the 54
  inputs, write the four blocks in R2 order in place of the privileged tail.
  Blocks not in `obs_blocks` are zeros. Rotate each foot force and the body
  force by `last_state_est_.rBody` (world→body). An unknown block or flag name
  throws at construction.
- [x] With `extended_observations`, append
  `[state_estimator]\ncontact_consistent_estimator_enable = true` to the
  caller's `sim_config_overlay`, and append
  `contact_consistent_stacked_solve_enable = false` unless `est_foot` or
  `est_body` is in `obs_blocks` (the momentum observer still runs). Append it;
  never replace the overlay.
- [x] Contact flags: `none` gives 0, `truth` gives `footContactState(1.0f)`,
  and `schedule` is unchanged. `estimate` comes in Task 3.
- [x] Register `QuadrupedWBC-v2` with `privileged_observations=False` and
  `extended_observations=True`.

**Done when.** Each check runs `rollout.py` with `envpool_train_ramp123.toml`
and policy `data/epsilon_s0`. Read the forces from the observation blocks
(body frame), since those are what the policy sees. m·g = 147.3 N: the URDF and
the MJCF both total 15.017 kg.

1. **Estimator passive, layout correct.** v2 with no blocks and `schedule`
   flags, against v0 with the same seeds:
   - maximum |Δ| = 0 on `obs[..., :54]` and `rew`;
   - `obs[..., 54:]` is all 0.
2. **Forces balance gravity.** All blocks on, pushes off
   (`[simulation] external_force_enable = false`), 16 envs, 2000 steps:
   - no "Non-finite observation" warnings;
   - **True forces:** the time mean of Σ_feet F_z is within 1 % of m·g.
     Momentum balance makes this exact, up to the change in vertical momentum,
     which is under 0.2 % over a 10 s episode. A missed foot is off by 25 %.
   - **Estimated forces:** the time mean of Σ_feet F_z + body F_z is within
     12 % of m·g. That is half the error of a missing leg. Report the gap: it
     measures the known Coriolis bias in the estimator's base rows
     (`getCoriolisMatrix`), which the static unit test does not see.
3. **Legs and signs match.** Compute the 4×4 correlation between estimated and
   true F_z. Each estimated leg must correlate best with its own true leg, and
   positively. Report the matrix. There is no fixed cutoff, because contact
   timing alone makes every stance leg correlate highly.
4. **Kick signal (the H2 check).** Kick at 2 m/s once in each of the six
   directions, using the stub `run.py sweep` builds per cell
   (`evaluation/tests/sweep.py`), with all other pushes off. Epsilon survives
   2 m/s in every direction (s0–s2, 100/100), so no trace is mixed with a fall.
   Read the body force 0.3 s after the kick, when the window has taken in the
   whole kick. The observer, at 500 rad/s, and the 0.85 filter settle within
   about 12 ms.
   - Its direction is within 45° of the kick's. The six directions are 90°
     apart, so this identifies the kick.
   - Its size is above the largest |body force| in check 2's unpushed run, the
     walking noise.
   - Its size is at most m·Δv / 0.3 s = 100 N plus that noise, the whole
     impulse spread over one window. More than that points to a window or
     units error.
   - Report each direction's size as a share of 100 N, and send the owner the
     traces. A direction that fails narrows H2: report it before E2 trains.
5. **Throughput.** Measure steps/s for v0 and for v2 with all blocks, with 256
   envs and 200 k steps. Report both and the projected time for the eight
   runs. There is no pass mark: every condition runs on v2, so speed changes
   the schedule, not the comparison.
6. **Blocks stay live after resets.** Every reset rebuilds the controller
   modules, and the sim driver caches module pointers
   (`simHWInvalidateModuleCache`). A stale pointer once stopped all pushes
   after the first reset. Check 2's run spans a reset at the 1000-step timeout.
   The estimated blocks must vary in every episode, not just the first.

### Task 3: Estimated contact

**Files:**
- `src/rl_env/quadruped_wbc.h`
- `src/training/calibrate_contact.py` (numpy only, reads a rollout `.npz`)

- [x] Add the detector in the environment. Update it once per policy step from
  the z of `distLegForce()`:
  - a leg turns on when F_z > on;
  - it turns off when F_z < off;
  - the state resets at each episode reset.
- [x] Record the calibration data with `rollout.py`:
  - v2, policy `data/epsilon_s0`, 64 envs, 1000 steps;
  - overlay: `external_force_ramp_enable = false`. The kicks then come from
    `external_force_impulses`: 3.0 m/s in all six directions, training's final
    ceiling.
  - held-out seeds: `external_force_seed = 900`, `policy_random_seed = 900`.
- [x] Calibrate with `calibrate_contact.py`:
  - grid: on from 5 to 75 N (a stance foot in a trot carries about
    m·g / 2 = 74 N), and off from 0 N up to on, both in 5 N steps;
  - choose the pair with the best F1, pooled over legs;
  - print precision, recall, F1 and the median touchdown delay in policy
    steps;
  - save the report to `data/contact_calibration/`.
- [x] Make the chosen pair the defaults of `contact_est_on_n` and
  `contact_est_off_n`.

**Done when:**
- With `contact_flags=estimate`, `obs[..., 34:38]` exactly equals the numpy
  replay of the same rule on the recorded `info:leg_force_est`. The replay
  resets at episode starts, which also checks the detector's reset.
- The owner has the calibration numbers before Task 5.

### Task 4: Training and evaluation plumbing

**Files:**
- `src/training/train.py`
- `evaluation/core/_rl_eval.py`
- `experiments/estimator_obs_pilot.sh`

- [x] `train.py`: add `--obs-blocks` (default `""`) and `--contact-flags`
  (default `"schedule"`), passed into `env_config`. Error if either is set and
  the environment is not v2. The manifest records both through `args`.
- [x] `_rl_eval.py`:
  - add `OBS_DIM_TO_ENV[93] = "QuadrupedWBC-v2"`;
  - for v2, read both settings from `quadruped_ppo_model_manifest.json` in the
    checkpoint's directory and pass them to the environment;
  - error if the manifest or either setting is missing.
- [x] Write the launcher. It runs the conditions below sequentially through
  `experiments/train.sh` and skips runs that already exist. Before starting,
  it asserts `external_force_ramp_total_time = 3320.31` (85 M / 256 x 0.01 s)
  in the config.

| run | `--obs-blocks` | `--contact-flags` |
|---|---|---|
| `est_B_s0` | | `schedule` |
| `est_E1_s0` | `est_foot` | `schedule` |
| `est_E2_s0` | `est_foot,est_body` | `schedule` |
| `est_P1_s0` | `true_foot` | `schedule` |
| `est_C0_s0` | | `none` |
| `est_C2_s0` | | `estimate` |
| `est_C3_s0` | | `truth` |
| `est_T_s0` | `torque` | `schedule` |

Every run uses `SIM_CONFIG=/app/src/controller/config/robots/sim/envpool_train_ramp123.toml`
and gets Epsilon's flags, from `pass1:experiments/run_ramp123.sh`, plus the v2
env id:

`--env-name QuadrupedWBC-v2 --seed 0 --num-envs 256 --randomize-init --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 1000000 --std-max 0.30 --std-min 0.05 --ent-coef 0.05 --learning-rate 1e-5 --total-timesteps 85000000 --force-new`

**Done when:**
1. E2 and C2 each train for 262,144 steps without error, and their manifests
   record their settings. That is two PPO updates (gamma recipe: n_steps 512
   × 256 envs), or 1024 steps per env, so every env passes the 1000-step
   timeout.
2. A `run.py sweep` on the E2 smoke checkpoint (one cell, 2 runs) completes.
   The pushes happen, and the est_foot and est_body blocks are non-zero.
3. PPO models built for B and E2 at seed 0, before training, have identical
   weights, as the design claims.

### Task 5: Run the pilot

**Noise yardstick.** Both thresholds below come from Epsilon s0–s2, which
score 77.4, 76.1 and 78.4: an SD of 1.15 pp. That spread is mostly training,
since a sweep's own sampling noise is 0.3 pp. Two single-seed runs then differ
with an SD of √2 × 1.15 = 1.6 pp, and 3.3 pp is 2 SD. Three seeds give only a
rough SD.

- [ ] Train B, about 10 h.
- [ ] **G0 gate.**
  - Sweep B and Epsilon s0 (on v0) on this build, with n = 100 and the flags in
    Epsilon's record. The record is in
    `~/quadruped_ws/quadcontrol/evaluations/results/20260914_epsilon_s0_n100/rl_ours/*/cell_meta.json`:
    - velocity kicks, `add` semantics, `body_latched_at_onset` frame;
    - six directions, 0.5–5.0 m/s;
    - force seed base 100, `randomize_init`, survival only.
  - The grid score is the mean survival over the 60 cells.
  - Pass if |B − Epsilon s0| ≤ 3.3 pp, which is seed noise. Otherwise stop and
    report.
  - Also report how far Epsilon s0 moved from its recorded 77.4. A shift of
    more than 0.6 pp (2 sampling SE) means this build changed the evaluation
    physics.
- [ ] Train E1, E2, P1, C0, C2, C3 and T, in that order.
- [ ] Sweep every condition the same way.
- [ ] Measure unpushed walking for each condition: tracking error, mean |τ| and
  cost of transport, over 20 episodes with pushes off, using
  `evaluation/core/metrics.py`.

**Done when:** `data/estimator_obs_pilot/results.md` lists, for each
condition:
- the grid score and its difference from B;
- c50 per direction;
- the walking metrics;
- the decision: a difference of 3.3 pp or more (2 SD) goes to the multi-seed
  study; anything smaller is inconclusive.

The owner has the table.

## Review focus

1. **Leg order.** The estimator's outputs must come out in the controller's
   leg order. `_GetDisturbance` matches stance legs through `foot_id`. Task 2,
   check 3.
2. **Silent zeros in evaluation.** If evaluation builds v2 without the run's
   settings, every block is silently zero. Task 4: the eval error, and check 2.
3. **Overlay.** v2 must append its estimator flag to the caller's overlay. If
   it replaces the overlay, evaluation loses its push settings. Task 4,
   check 2.
4. **Stale pointers after reset.** New getters reached through the sim driver
   must survive the module rebuild at each reset. Task 2, check 6.
5. **Non-finite values.** Pseudo-inverse blow-ups during falls must not leak
   into the observation. Task 2, check 2, and the smoke runs.
