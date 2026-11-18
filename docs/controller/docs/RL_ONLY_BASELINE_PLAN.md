# Plan — the end-to-end RL baseline arm, and the env reorganisation

> **Historical implementation plan.** This file records how the end-to-end
> environment was designed and ported. It is not the current paper definition.
> The official baseline now consists of three 1500-iteration source-recipe runs,
> each followed by a 500-iteration height-adjustment warm start at 50 Hz, using
> the shared Go2 actuator limits. See `docs/controller/docs/ICRA_PAPER_REFERENCE.md` and
> `docs/controller/docs/RL_ONLY_BASELINE_STATUS.md`.

**Original date:** 2026-09-10

## Why

The study compares an RL+WBIC controller against a model-based MPC+WBIC
baseline. A reviewer will ask the obvious question: *how much of the result is
the WBIC, and how much is the RL?* Neither existing arm answers it. An
end-to-end RL arm — a policy that emits joint position targets directly, with
no WBIC, no convex MPC, no gait scheduler and no footstep planner — isolates
exactly that variable.

The field's consensus baseline for this is Rudin et al., *Learning to Walk in
Minutes Using Massively Parallel Deep Reinforcement Learning* (CoRL 2022,
[arXiv:2109.11978](https://arxiv.org/abs/2109.11978)), implemented as
`leggedrobotics/legged_gym` + `rsl_rl`. We adopt the Unitree Go2 configuration
from [`unitreerobotics/unitree_rl_gym`](https://github.com/unitreerobotics/unitree_rl_gym),
which is a fork of that repository — same PPO, same observation/action/reward
architecture, with Go2-specific constants.

**A released checkpoint is deliberately not used.** Dropping Unitree's
pretrained `deploy/pre_train/go2/motion.pt` into our simulator would confound
the comparison with model, timestep, PD-gain and torque-limit mismatch. The arm
is retrained inside our own environment, on our robot, under our push protocol.
The released checkpoint is kept only as a sanity reference: if our port cannot
walk, it is a port bug, not a hard task.

## The three arms, and their names

Codenames (`B`, `X`, `Y`, `Beta`, `Gamma…`) tracked the order things were
built, not what they are. For the paper we switch to method-plus-citation,
which is what a reader can actually parse in a table header. `X` and `Y` are
retired — see "Retired arms" below.

| harness key | results tag | legend label | method |
|---|---|---|---|
| `kim` | `wbic` | **Kim et al.** | MPC+WBIC. Convex MPC over a single rigid body, tracked by whole-body impulse control. Our `quadcontrol` implementation is derived from MIT Cheetah Software (`docs/controller/docs/ARCHITECTURE.md`). Alias `B`. |
| `rudin` | `rl_rudin` | **Rudin et al.** | End-to-end RL. PPO emitting 12 joint position targets to a fixed joint-level PD. No WBIC. New — this plan. |
| `ours` | `rl_ours` | **Ours** | Hierarchical residual learning over the model-based locomotion stack. The current paper recipe is defined in `ICRA_PAPER_REFERENCE.md`. |

Legend labels are first-author-or-"Ours" — short enough for a figure legend and
directly mappable to the bibliography; the method description belongs in the
table caption, not the legend. The on-disk tag `wbic` is deliberately **not**
renamed: the saved baseline directory and every existing sweep use it, and
`j50.py` finds them by name. Tag is storage, label is presentation.


Citations:

- **MPC+WBIC** — D. Kim, J. Di Carlo, B. Katz, G. Bledt, S. Kim, "Highly
  Dynamic Quadruped Locomotion via Whole-Body Impulse Control and Model
  Predictive Control," [arXiv:1909.06586](https://arxiv.org/abs/1909.06586),
  2019. For the convex MPC layer specifically: J. Di Carlo, P. M. Wensing,
  B. Katz, G. Bledt, S. Kim, "Dynamic Locomotion in the MIT Cheetah 3 Through
  Convex Model-Predictive Control," IROS 2018.
- **End-to-end RL** — N. Rudin, D. Hoeller, P. Reist, M. Hutter, "Learning to
  Walk in Minutes Using Massively Parallel Deep Reinforcement Learning," CoRL
  2022. Note in the text that the configuration is Unitree's Go2 fork.

"Cheetah" was considered and rejected as a label: it names a software lineage,
a robot family (Cheetah 3 vs Mini Cheetah), and our own codebase's ancestry all
at once, and none of those is the method under test. A method-plus-citation
form ("MPC+WBIC [Kim et al.]") was tried and dropped as too long for a legend.

## Retired arms

`X` (`260728_torque45_X_forceon`) and `Y` (`260728_torque45_Y_forceoff`) are
**out of use**. They predate Gamma1, which changed the shared observation and
action dimensions (46→54, 24→25) for the whole envpool build, so
`VecNormalize.load()` throws a shape mismatch on them today. Their published
numbers stand as historical record only; they are not arms in this paper and
must not appear in new figures. `Z`, `Z2`, `Beta`, `Beta2`, `Beta3` are retired
on the same grounds.

The Delta line (asymmetric privileged critic) is **work in progress** and is
not an arm in this paper.

## Decisions taken

| | decision | rationale |
|---|---|---|
| **D1** | Unitree `unitree_rl_gym` Go2 config; cite Rudin | It is a `legged_gym` fork, so the citation is honest and the constants are Go2-correct |
| **D2** | 50 Hz policy rate | Preserve the source recipe's 0.02 s policy period; comparison does not require identical method rates |
| **D3** | One arm only, force-trained | A force-off twin doubles cost and answers a question the paper does not ask |
| **D4** | Reward set ported verbatim | The baseline must be *their* method, not ours with a different action space |
| **D5** | Parity beats verbatim for observation noise and domain randomisation | See "The one place verbatim loses" |
| **D6** | Match Unitree's ~147M-step budget | Removes "you under-trained the baseline" as a reviewer objection; costs ~5.5 h/seed |
| **D7** | `QuadrupedWBC-v0` = Gamma (54 obs), `-v1` = Delta (61 obs) | Lets `gamma5_stage3` be evaluated natively, retiring the observation-width adapter for the headline result |

The implementation settled at 50 Hz with observation noise, friction
randomisation, and `push_robots` included. Later paper-level changes made pushes
additive, shared the Go2 actuator limits, and added the official height stage.

## 2026-09-11 revision — source-recipe port

Instruction: stick to the `unitree_rl_gym` Go2 implementation and recreate it
exactly; for the first trial, switch external disturbance off where the
original has none. Everything below was read from source —
`unitreerobotics/unitree_rl_gym` @ `276801e` (`go2_config.py`,
`legged_robot_config.py`, `legged_robot.py`, `resources/robots/go2/urdf/go2.urdf`)
and `leggedrobotics/rsl_rl` @ `v1.0.2` (`2ad79cf`), the version Unitree's setup
doc pins.

### Why the earlier port was replaced

The 16 dev runs of 2026-09-10/11 (`data/rudin_*`, task `QuadrupedPD-v0`) were a
partial port: 100 Hz, SB3 instead of `rsl_rl`, a hand-tuned default pose, and —
decisively — termination at this project's z-band floor of 0.20 m. Under the
recipe's zero action the Kp = 20 PD sags the body to **0.218 m mean, 0.188 m
min** (measured, `examples/tests/unitree_recipe_check.py`), so that floor
terminated the recipe's own default stance. `legged_gym` terminates on base
contact instead. Those runs are dev artefacts, not results.

### Disturbance for the first trial

The recipe's only external disturbance is `legged_gym`'s `push_robots`
(`LeggedRobotCfg.domain_rand`, inherited by Go2): the base's world x/y velocity
is overwritten with U(−1, 1) m/s every 750 policy steps (15 s) and — because
`_push_robots` runs after `reset_idx` with `episode_length_buf == 0` — on every
reset except the first. **It is on.** This project's impulse sampler is not part
of the recipe and is **off** (`external_force_enable = false`).

**2026-09-13: the push is now ADDITIVE, in training and in evaluation.** This is
a **deliberate deviation**, not a fidelity fix. `legged_gym` assigns —
`legged_robot.py:377`, `self.root_states[:, 7:9] = torch_rand_float(...)`, whose
docstring reads "Emulates an impulse by **setting** a randomized base velocity"
— and does not accumulate. We accumulate instead (`qvel[i] += dv`, via
`MdlSimDriver::addBaseLinearVelocityXY`).

The reason is the evaluation ladder rather than training. Overwriting makes the
delivered disturbance depend on the robot's own motion: on a policy walking at
0.78 m/s a nominal `fwd 0.5` cell applies **Δv = −0.28 m/s — a brake** — while
every lateral or vertical cell additionally zeroes forward momentum, so `left
2.0` really applies `(−0.78, +2.0, 0)`. One nominal magnitude then delivers
between 0.28 and 1.28 m/s depending on direction, and the swept variable is not
the disturbance. Correcting the completed set-semantics campaign to delivered
Δv moves J50 by −33 % (fwd 2.35 → 1.57) to +48 % (down 0.72 → 1.06).

Training follows evaluation so that a "push" means one thing project-wide.
**Every policy trained before 2026-09-13 used the overwrite** and is superseded.
`analysis/icra_record/` still documents `set`: it records what those completed
measurements actually used.

### What is reproduced exactly

| aspect | recipe | here |
|---|---|---|
| policy rate / decimation | 50 Hz; target held, PD re-evaluated each physics step | 50 Hz (`frame_skip` 10 × 2 ms, asserted by the env); PD re-evaluated each 1 ms physics step |
| PD law, clip | `clip(Kp(a·0.25 + q₀ − q) − Kd·q̇, ±effort)`, Kp 20, Kd 0.5 | same; clip by MuJoCo actuator force range at every physics step, leg-controller clamp lifted so no feedforward residual |
| torque limits | source files contain **23.7 / 23.7 / 35.55** N.m | **23.7 / 23.7 / 45.43 N.m** from the shared Go2 MJCF for every paper arm |
| default pose | hip ±0.1, thigh 0.8 / 1.0, calf −1.5 | same, mapped `q_here = [q_hip, −q_thigh, −q_calf]` (MJCF axes (0,−1,0) vs URDF (0,1,0), same zero pose) |
| observation | 48: lin vel ×2, ang vel ×0.25, projected gravity, commands ×(2, 2, 0.25), q − q₀, q̇ ×0.05, actions; uniform noise per `_get_noise_scale_vec`; clip ±100 | same, from simulator ground truth (Isaac root/DOF tensors) |
| actions | clip ±100, scale 0.25 | same |
| commands | vx, vy ∈ U(−1, 1), heading ∈ U(−3.14, 3.14), zeroed if ‖(vx, vy)‖ ≤ 0.2; resampled every 500 steps and on reset; yaw = clip(0.5·wrap(heading error), ±1) every step | same (env-side sampler; quadcontrol's command sampler disabled) |
| rewards | 10 terms, scales × dt, total clipped at 0; `dof_acc` with policy dt; torques of last physics substep; air time on foot z-force > 1 N, `last_contacts` not cleared on reset; collision = thigh/calf bodies > 0.1 N; soft limits from URDF, rear thigh distinct | same |
| termination | base contact > 1 N, \|pitch\| > 1.0, \|roll\| > 0.8, `episode_length_buf > 1000` | same |
| reset | base (0, 0, 0.42), identity, lin/ang vel U(−0.5, 0.5); q = q₀ · U(0.5, 1.5), q̇ = 0 | same |
| randomisation | friction: 64 buckets U(0.5, 1.25), one per env, for life; `init_at_random_ep_len` | same (buckets seeded from the pool seed; first episode length U{0..999}) |
| `push_robots` | base x/y velocity **overwritten** with U(−1, 1) m/s every 750 steps and on reset | **DEVIATION (2026-09-13): the same draw is ADDED to current velocity.** legged_gym assigns; we accumulate, so that a push is a Δv in training and evaluation alike |
| algorithm | `rsl_rl` v1.0.2 PPO, ActorCritic ELU 512-256-128, std 1.0, adaptive LR (KL 0.01), 5 epochs × 4 minibatches, clip 0.2, value clip, ent 0.01, γ 0.99, λ 0.95, grad 1.0, 24 steps × 4096 envs, 1500 iterations, seed 1 | the same code, vendored unmodified (`examples/third_party/rsl_rl`, SHA256SUMS) |

### Residual deviations (unavoidable or declared)

Simulator-level — inherent to running the recipe outside Isaac Gym:

1. **Physics engine.** MuJoCo, 1 ms step, vs PhysX TGS at 5 ms. PD evaluated at
   1 kHz rather than 200 Hz.
2. **Robot model.** This project's Go2 MJCF: same masses and inertias, but mesh
   collision geometry instead of the URDF's primitives; the foot sphere is a geom
   of the calf body, so collision counting excludes it and a 4 cm support patch
   of the calf mesh; the MJCF limits every thigh to the front range (the reward's
   soft limits still use the URDF's per-leg values). The base mesh may include
   the head, which in the URDF is a separate, non-terminating body.
3. **Friction combination.** PhysX averages the pair (robot f, ground 1.0);
   MuJoCo takes the max, so (f + 1)/2 is written to every geom. MuJoCo's
   torsional/rolling terms (0.005, 0.0001) are kept.
4. **Contact thresholds** are applied per contact rather than to the body's net
   force; identical for the single sphere–plane contact of a foot.
5. **First observation after a reset** is the true reset state. `legged_gym`'s
   is a stale mix (terminal base velocity and yaw command, reset joints) —
   an artefact of its vectorised update order.
6. **Joint velocity limits** (URDF 30.1 / 20.07 rad/s) are not enforced; not
   verified whether Isaac Gym enforces them for effort-driven DOFs.
7. **RNG streams** are per-env mt19937, not torch's; runs are reproducible here
   but not numerically identical to Isaac Gym.

Paper-level — the recipe differs from the other two arms, and the table caption
must say so:

- **Friction:** trained on effective μ ∈ [0.75, 1.125]; the shared evaluation
  runs at μ = 0.6, below that range. The other arms train and evaluate at 0.6.
- **50 Hz** vs 100 Hz; **observation noise, pushes and friction randomisation**
  for this arm only (reversing D5).

### Cost

4096 envs: construction ≈ 20 min (serialised by the env's init mutex),
≈ 145 GB resident at 4096 envs (measured, steady during training), ≈ 15k steps/s → ≈ 2.9 h per 1500-iteration seed.

## What the Unitree recipe actually specifies

Read from their config files, not from memory:

| knob | value |
|---|---|
| `num_observations` / `num_privileged_obs` / `num_actions` | 48 / **None** / 12 |
| PD gains | `stiffness = 20.0`, `damping = 0.5` |
| `action_scale` / `decimation` | 0.25 / 4 (→ 50 Hz at their 200 Hz sim) |
| observation / action clipping | ±100 / ±100 |
| observation / reward running normalization | none (the pinned `rsl_rl` v1.0.2 runner consumes the scaled observations and raw rewards directly) |
| `default_joint_angles` | hip ±0.1, thigh 0.8/1.0, calf −1.5 rad |
| `episode_length_s` | 20 |
| commands | vx [−1, 1], vy [−1, 1], yaw [−1, 1] |
| `obs_scales` | lin_vel 2.0, ang_vel 0.25, dof_pos 1.0, dof_vel 0.05 |
| reward scales | `tracking_lin_vel` 1.0, `tracking_ang_vel` 0.5, `lin_vel_z` −2.0, `ang_vel_xy` −0.05, `torques` **−0.0002**, `dof_acc` −2.5e-7, `feet_air_time` 1.0, `collision` −1.0, `action_rate` −0.01, `dof_pos_limits` **−10.0** |
| `base_height_target` / `soft_dof_pos_limit` | 0.25 / 0.9 |
| PPO | lr 1e-3 **adaptive** to `desired_kl` 0.01, `init_noise_std` 1.0, ELU [512, 256, 128] actor and critic, 5 epochs, 4 minibatches, policy/value clip 0.2, `ent_coef` 0.01, γ 0.99, λ 0.95, `max_grad_norm` 1.0, 24 steps × 4096 envs, 1500 iterations ≈ 147M steps |

Two of those are Go2 overrides that differ from stock `legged_gym`, and both
matter: `torques = −0.0002` is **20× the base −0.00001**, and `dof_pos_limits
= −10.0` is absent from the base config entirely.

### Where the recipe collides with this repo

1. **`--std-max 0.30` would silently crush `init_noise_std = 1.0`.**
   `examples/train.py` re-clamps the policy std *every iteration*. That guard
   exists because `data/gamma5_scratch` reached std 29365 over 120M steps while
   `approx_kl` stayed ~0.005. Unitree starts 3.3× above the ceiling, so this arm
   must run with `--std-max 0` — and therefore without the guard. Mitigation: an
   abort if `train/std_max` exceeds 3.0.
2. **`rsl_rl`'s adaptive LR is not SB3's `target_kl`.** `rsl_rl` *adjusts the
   learning rate* toward `desired_kl`; SB3's `target_kl` *early-stops the epoch
   loop*. Our `--adaptive-lr` is the closer analogue. Whatever is chosen gets
   baked into the model zip and is not reset by a later flag.
3. **Batch geometry does not transfer.** 4096 × 24 ≈ 98k samples per update; at
   our 256 envs that needs `n_steps = 384`, not 24.
4. **Rudin's headline contribution is out of scope.** The rough-terrain
   curriculum and the 187-point height scan (235-dim observation) have no
   counterpart in our flat-ground simulator. We port the flat configuration.
   State this in the paper.
5. **`base_height_target = 0.25` vs our 0.32.** Verbatim says 0.25, which sits
   only 5 cm above the survival band floor (`Z_MIN = 0.20`). First thing to
   suspect if the arm fails low.

### The one place verbatim loses

`legged_gym` adds observation noise (dof_pos 0.01, dof_vel 1.5, lin_vel 0.1,
ang_vel 0.2, gravity 0.05), randomises friction over [0.5, 1.25], and pushes
the base at up to 1.0 m/s every 15 s. Porting those would train the new arm
under a materially different observation and disturbance regime than every
other arm, on top of our own evaluation impulses.

**Decision: parity wins.** Clean cheater-mode observations, our impulse sampler
only, no friction randomisation, no `push_robots`. The paper must state that
observation noise and domain randomisation were removed, *and* that they were
removed for every arm equally.

## Workstreams

### A — Rename and split the WBIC env  (`envpool`)

1. `git mv envpool/mujoco/gym/humanoid.h envpool/mujoco/gym/quadruped_wbc.h`;
   `HumanoidEnv*` → `QuadrupedWBCEnv*`. The name has been wrong since the env
   was repurposed from Gym's humanoid.
2. Split the observation using the existing configuration idiom: one env class
   with `privileged_observations = false` for v0 (54) and `true` for v1 (61).
   This avoids templating churn in the shared implementation. The privileged
   values are written last through the same bounded writer — **verify against
   git `0fd79b7` rather than assume it.**
3. Register both in `mujoco_envpool.cc`, `mujoco/gym/__init__.py` and
   `mujoco/gym/registration.py`.
4. **Remove** `Humanoid-v3`/`v4` from `envpool/make_test.py` and
   `mujoco/gym/mujoco_gym_align_test.py`. Those compare against real Gym MuJoCo
   Humanoid and have been meaningless since the env was repurposed; the rename
   is what makes that visible.
5. Update `--env-name` default in `examples/train.py`, its
   `startswith("Humanoid")` branch, and the hardcoded `env_name="Humanoid-v4"`
   in `evaluations/core/_rl_eval.py`.

**Gate:** verify the shared observation writer structurally, then compare
`gamma5_stage3@4000256` on native v0 and v1 + `ObsWidthAdapter` in the standard
controlled evaluation (nominal 0.8 m/s; command randomization disabled). Run
two seed batches of 64 episodes at the saved forward WBIC threshold, 47.46 N·s,
and audit force delivery and the 5.5 s scoring window. Report per-episode
outcomes, onsets, and rewards as well as aggregate survival. A mismatch needs
investigation; similar aggregate rates alone do not establish equivalence.
Passed on 2026-09-10: zero differences in these quantities across 128 paired
episodes. This is a one-cell regression, not a six-direction J50 measurement.
The original uncontrolled trace probe used a configuration with an independent
command RNG seeded from entropy; an EnvPool seed alone is insufficient there.

### B — `MdlRLJointPD`  (`quadcontrol`)

New module writing `qDes` / `qdDes` / `kpJoint` / `kdJoint` / zero
`tauFeedForward` into `LegController::commands`. It reuses the control law
already at `src/modules/MdlLegController.cc:187-197`, which is *exactly*
Rudin's law — `τ = τ_ff + Kp(qDes − q) + Kd(qdDes − qd)` — with the per-joint
clamp against `max_torque = [23.7, 23.7, 45.43]`. We are not reimplementing
control, only supplying different setpoints.

Pipeline: `RLPipelineRuntime::Options::pipeline` selects `kWbic` (default,
byte-identical to today) or `kJointPD`. Under `kJointPD`, skip the gait
scheduler (200), footstep planner (210), RL locomotion state (220) and WBIC
(300); insert `MdlRLJointPD` at 300; keep leg controller (400) and state
estimator (32000).

Two traps:

- **`last_gait_schedule_` must be explicitly zeroed.** There is a known defect
  where the cached gait-scheduler pointer dangles after an episode reset. The
  joint-PD pipeline has no scheduler at all, so the cached value must not be
  left pointing at whatever the WBIC path last wrote.
- **The default pose is a reconciliation, not a copy.** Unitree's are hip ±0.1,
  thigh 0.8/1.0, calf −1.5 rad; ours are `initial_leg_joint_deg = [10, −50,
  90]`° = ±0.175 / −0.873 / +1.571 rad with a `(−,+,−,+)` abad pattern. Same
  stance, different sign and frame conventions. Derive `q_default` from our own
  config and verify the resulting stance numerically against the other arms'
  initial pose.

Also publish `MdlRLJointPD_cmd_vel[0..2]` and `MdlRLJointPD_q_des[0..11]` to
the LogServer, so the tracking metrics have a command source (see F).

### C — `QuadrupedPD-v0` env  (`envpool`)

48-dim observation in `legged_gym` layout, **no privileged tail** (Unitree sets
`num_privileged_obs = None`), 12-dim action, symmetric policy. Reward set
verbatim per the table above, with `legged_gym`'s convention of multiplying
each scale by `dt` so episode return stays rate-invariant at 50 Hz.

Termination keeps our existing z-band `[0.20, 0.75]`, **not** `legged_gym`'s
base-contact rule, because `evaluations/core/metrics.py` defines survival with
that same band. Diverging would make this arm's J50 non-comparable.

Episode length is 20 s = 1000 policy steps at 50 Hz.

### D — Training side  (`envpool`)

- `ACTOR_OBSERVATION_DIM = 54` in `examples/common/asymmetric_policy.py` becomes
  a per-env parameter instead of a module constant.
- A `--recipe unitree` preset in `create_ppo_model`, leaving the Gamma defaults
  untouched: ELU [512, 256, 128] ×2, `init_noise_std` 1.0, lr 1e-3 adaptive to
  KL 0.01, γ 0.99, λ 0.95, 5 epochs, clip 0.2, `vf_coef` 1.0, `max_grad_norm`
  1.0, `n_steps = 384` at 256 envs, and no `VecNormalize` wrapper.
- `--std-max 0`, with the std-divergence abort from the collisions list.
- New `config/robots/sim/envpool_train_rudin.toml`: Gamma5's force block verbatim,
  a `[rl_joint_pd]` table for gains and action scale, no friction or push
  randomisation.

### E — Runs

1. **Smoke** — 100k steps, 8 envs, no force. Does it stand and step? Catches
   abad sign errors and PD instability in minutes.
2. **Flat walk** — 5M, force off, randomised vx. Must reach a stable gait. If
   it plateaus here, check the commanded velocity is feasible at 45 Nm before
   blaming the algorithm; that exact mistake cost a week once already.
3. **Main** — 147M steps × 3 seeds. Gamma5 measured ~7.4k steps/s (20M in 45
   min), so ≈5.5 h per seed; the joint-PD pipeline drops the WBIC QP, the gait
   scheduler and the footstep planner, so it should run faster, not slower.

Judge on `final_eval.py` only, never on `checkpoint_screen.py` — that screen
once ranked the worst model best. And probe checkpoints rather than trusting a
final one: the headline `ours` arm is itself a mid-run checkpoint.

### F — Evaluation integration  (`quadcontrol`)

Mostly free, which is the payoff of the harness design:

- **Survival / J50 — unchanged.** `metrics.py` scores from
  `MdlSimDriver_sim_time` and `MdlStateEstimator_p[2]` only. Both exist in the
  joint-PD pipeline.
- **Torque / CoT — unchanged.** `MdlSimDriver_joint_tau_mapped[…]` is measured
  at the simulator and is controller-agnostic.
- **Tracking — completed after this plan was written.** The evaluator now reads
  `MdlRLJointPD_cmd_vel_*` for Rudin, alongside Kim's MPC command and the
  proposed controller's RL body-command channels. Fresh full-log episodes can
  therefore populate the tracking metrics; older survival-only runs cannot.
- Register the arm in `evaluations/core/controllers.py` and
  `evaluations/core/pubstyle.py` under the naming table above.
- The old plan called for a 128-run, 0.2 s force-impulse ladder. That study is
  superseded. Final collection uses n=100 on one common fixed velocity-change
  ladder and reruns every controller under the final scoring rule.

## Fairness checklist

What a reviewer will actually check:

- Same robot model, same `max_torque`, enforced by the same clamp in the same
  code path.
- Same initial pose, same estimator configuration.
- Same commanded-velocity distribution.
- Same disturbance sampler, same impulse ladder, same scoring window and z-band.
- Deviations tabulated rather than buried: control rate, reward set, PPO
  hyperparameters, network architecture, removed observation noise and domain
  randomisation, absent terrain curriculum.
- Effort parity stated, with the multi-seed run as evidence.

## Risks

1. **The new arm's critic is blind to the disturbance.** Verbatim means no
   privileged observations, so unlike the RL+WBIC arm its critic cannot see the
   applied force — value estimation under impulses is strictly harder. This is a
   faithful port, but if the arm underperforms it will be partly *this* rather
   than the action space, and a reviewer may read it as a handicapped baseline.
   Fallback: an ablation granting it the 7-value privileged tail.
2. **A weak baseline invites "you under-trained the comparison."** The matched
   step budget, the three seeds and the effort-parity statement are the defence.
3. **Removing observation noise is a real deviation**, not a free footnote —
   `legged_gym` policies are trained to be robust to it. Parity is still the
   right call here, but it must be declared.

## Sequencing

A (with its gate) → B → C → D → E → F. Nothing starts until this document and
the repository documentation updates are in place.
