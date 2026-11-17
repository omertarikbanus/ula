# Rudin et al. — the end-to-end RL arm, trained as an exact recipe recreation

This arm exists to answer "would a standard end-to-end RL locomotion policy have
done this anyway?". It is **not** a variant of the residual method and shares
none of its training code. Everything in this file is separate from
`ppo_setup.md`, `reward.md` and `environment.md`, which describe the residual
arms only.

**Design rule: no tuning.** The arm reproduces
`unitreerobotics/unitree_rl_gym`'s Go2 task (`GO2RoughCfg` over
`LeggedRobotCfg`, commit `276801e`) as closely as this simulator allows, and is
trained by `rsl_rl` v1.0.2 (`2ad79cf`) vendored unmodified. Nothing was tuned to
make it competitive on the push ladder. A baseline that was tuned by us would
be a weaker claim, not a stronger one — but it also means this arm's failures
are the recipe's, evaluated off-distribution, and must be reported that way.

## Provenance

| item | value |
|---|---|
| run directory | `envpool/data/rudin_unitree/trial1_seed1/` |
| task id | `QuadrupedPD-v1` (`envpool/mujoco/gym/quadruped_pd.h`) |
| trainer | `envpool/examples/train_unitree.py` |
| algorithm | `rsl_rl` v1.0.2 (`2ad79cf`), vendored unmodified, `examples/third_party/rsl_rl` |
| sim config | `quadcontrol/config/robots/sim/envpool_train_rudin.toml` |
| seed | 1 (`GO2RoughCfgPPO.seed`) |
| envs | 4096 (`LeggedRobotCfg.env.num_envs`) |
| iterations | 1500 × 24 steps → **147,456,000 steps** |
| wall clock | **9349.5 s (2.60 h)**, 15,778 steps/s, CPU |
| checkpoint | `model_1500.pt`, sha256 `33e8bb8b6b111586e7d6af5fa4c395b273995a121cbf15a4bd0178ec64f13f0e` |
| envpool HEAD | `28272c4` (branch `rl-only-baseline`) + recorded diff |
| quadcontrol HEAD | `1351823` (branch `rl-only-baseline`) + recorded diff |

The run directory is self-describing: `run_manifest.json` records both
repositories' HEAD, their uncommitted diffs, an archive of untracked source, the
envpool `.so` SHA-256 and the vendored `rsl_rl` checksums, all written **before
the first step**. This is the provenance standard the earlier arms did not meet
(limitation L11). A copy of the checkpoint and manifest is in `../models/`.

## Recipe, as ported

50 Hz control (`decimation` 4 × 0.005 s), 48 observations, 12 joint-position
actions, `action_scale` 0.25 over a joint PD at **Kp = 20 N·m/rad, Kd = 0.5**.
20 s episodes (timeout at 1000 steps). Commands `vx, vy ~ U(-1, 1)` with a
heading-mode yaw, zeroed when `‖(vx, vy)‖ ≤ 0.2`, resampled every 500 steps.
Observation noise, `push_robots` (±1 m/s every 750 steps), friction
randomisation (64 buckets, `U(0.5, 1.25)`, averaged with a 1.0 ground) and reset
randomisation all **on**, as the recipe has them. Termination on base contact
> 1 N, `|pitch| > 1.0` or `|roll| > 0.8`.

Ten reward terms, `only_positive_rewards`, each scaled by dt. Final iteration:

| term | value | | term | value |
|---|---|---|---|---|
| `tracking_lin_vel` | 0.9568 | | `dof_acc` | -0.0386 |
| `tracking_ang_vel` | 0.4458 | | `feet_air_time` | -0.0126 |
| `lin_vel_z` | -0.0267 | | `collision` | -0.0009 |
| `ang_vel_xy` | -0.0372 | | `action_rate` | -0.0415 |
| `torques` | -0.0678 | | `dof_pos_limits` | -0.0023 |

Mean reward 23.93, mean episode length **1001.0 of 1000** — i.e. essentially
every episode reaches timeout rather than terminating. Tracking reaches 0.957 and
0.446 of their maxima (1.0 and 0.5). **The policy learned to walk.** Its poor
showing on the push ladder is not a failed training run, and must not be
presented as one.

## No body-height target

The recipe never specifies body height, and neither does this port. Unitree's
config carries `base_height_target = 0.25`, but its `base_height` reward scale is
`-0.`, and `legged_gym`'s `_prepare_reward_function` pops every zero-weighted
term, so the function reading that target is never called. Our port has no height
term among the ten, no height key in the config, and termination on contact and
attitude only.

Height is therefore an emergent property of the gains, in three measured stages:

| | body height | mechanism |
|---|---|---|
| default pose, rigid | **0.322 m** | kinematics of the recipe's joint angles in our model |
| zero action, gravity on | **0.218 m** (min 0.188) | PD compliance: Kp = 20 is soft, so the legs sag |
| trained policy, walking | **0.207 m** (0.206 pre-push in eval) | the policy settles ~1 cm lower still |

The 0.10 m drop is compliance, not a choice: a position-controlled joint only
makes torque through position error, so at Kp = 20 a few N·m of gravity load is
~0.2 rad of droop per joint. Nothing in the reward opposes it — standing tall
costs torque, which is penalised.

**This has a direct consequence for scoring.** The arm walks at 0.207 m, 7 mm
above this record's 0.20 m survival floor, so a shallow dip scores as a failure
without a fall. That is a real interaction between the recipe and our evaluation
band, and it is discussed where it matters, in
`../03_results/rudin_ladder/README.md` and `../02_protocol/survival_definition.md`.
It is also why the first, failed port of this arm terminated episodes at its own
standing height.

## Deterministic gate

`envpool/examples/tests/unitree_recipe_check.py` checks the port without running
PPO: control period 0.02 s, reset height 0.42 m, torque clipping at the URDF
efforts, the command-sampling rules, observation-noise bounds, and a zero-action
stand. It passes. The stand is the measurement in the table above (64/64 envs
reach timeout at 0.218 m mean).

## What is not the recipe

Three deviations are forced by porting into this simulator and are **not**
faithful to `unitree_rl_gym`:

1. **Plant.** MuJoCo here, Isaac Gym there. Contact solver, friction model and
   integrator all differ; the same policy would not produce identical motion.
2. **Terrain.** `GO2RoughCfg` is the *rough*-terrain task; our simulator has a
   flat plane. This makes the training task easier than the original, not harder.
3. **Torque limits.** The recipe clips at the Go2 URDF efforts, including
   **35.55 N·m on the calf**, where the other two arms in this study run at
   45.43 N·m. See `../03_results/rudin_ladder/README.md` — this is a difference
   in the robot, not in the controller, and it is the most serious threat to the
   three-arm comparison.

## One seed

Seed 1 only, one trial. Nothing here supports a claim about the recipe's variance,
and the arm's ladder result should be read as a claim about *this checkpoint*.
