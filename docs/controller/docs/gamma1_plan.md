# Gamma1 — plan (IMPLEMENTED AND TRAINED)

> **Historical development record.** Gamma1 is not a paper comparison method.
> The current method and experiment definitions are in
> `docs/controller/docs/ICRA_PAPER_REFERENCE.md`.

**Date:** 2026-09-05, updated 2026-09-07.
**Status:** implemented, trained (40M steps), and evaluated. Committed in
quadcontrol `b618e15` and envpool `0fd79b7`. This doc is Gamma1's own design
record; for the full Gamma1-4 status, J50 results table, and what's still
open, see `docs/controller/docs/archive/gamma-line-record.md`.
Section 8 records what was built and what was measured at implementation time.
**Confirmed 2026-09-05:** residual bound +-0.05 m; reward tracks NOMINAL 0.320.
**Motivation:** `evaluations/analysis/beta3_failure_modes.md` — Beta3 rides
0.274 m against a commanded 0.320 m, which is the whole `down`-axis loss
(J50 40.8 vs WBIC's 93.0). Root causes: the policy cannot observe its own
height, and has no channel to command it.

Gamma1 is a **new line**, not Beta4. The observation and action spaces change,
so it is not a fourth point on the Beta1/2/3 disturbance-distribution ablation.
Report it as a separate experiment.

## 1. Observation: 46 -> 54

| added | dims | why |
|---|---|---|
| body height `z` | 1 | the policy is penalised for `|z - z_ref|` and currently **cannot perceive z** |
| `desired_h` | 1 | makes the reference legible; precondition for ever randomising it |
| hind foot positions (legs 2, 3) | 6 | today only legs 0 and 1 (front) are written; a backward push loads exactly the legs the policy cannot see. Candidate cause of the fwd 71.0 vs back 53.3 asymmetry |

`RLConstants::kObservationDim` 46 -> 54, and `FillObservation`
(`humanoid.h:525-619`).

## 2. Action: 24 -> 25

New **height residual** at **index 23**, `mapRange_(-1, 1) -> +-0.05 m`, added to
`pBody_des[2]` in the RL path only.

Bump `kActionDim` 24 -> 25; `kPhaseDeltaIdx = kActionDim - 1` then updates itself
to 24, so phase delta stays last and no existing index shifts.

**Why +-0.05 and not +-0.10.** Go2 geometry (`models/go2/robot.xml`): thigh
0.213, calf 0.213, foot radius 0.022, knee range [0.838, 2.723] rad — the knee
never straightens past 48 deg. Max extension at the hard stop with a vertical leg:

```
sqrt(0.213^2 + 0.213^2 + 2*0.213^2*cos(0.838)) + 0.022 = 0.411 m
```

- 0.320 + 0.10 = **0.420 m exceeds that ceiling**, and near it the leg is
  near-singular vertically — force authority collapses exactly when needed.
  (Beta1's 0.398 m is already 97 % of the ceiling.)
- 0.320 - 0.10 = **0.220 m**, 2 cm above the 0.20 m termination floor.

+-0.05 -> [0.27, 0.37] spans the entire observed operating range (Beta3's 0.274
to the old 0.35 reference) with 7 cm of floor margin and 4 cm of kinematic
headroom.

**The baseline does not get this DOF.** That is deliberate — the thesis claim is
that the RL layer adds task-space authority — but state it explicitly in the
write-up rather than leave it for a reviewer. It also falsifies the comment at
`MdlRLLocomotionState.cc:181-183` ("one commanded stance height, so the
controllers differ only in the RL layer"); update it.

## 3. Reward

### 3.1 Reference comes from the controller, not envpool
`z_ref` currently resolves to **0.35** (`reset_body_height` bound default,
`humanoid.h:197,354`, never overridden — `train.py` passes only
`sim_config_path`), while the controller commands **0.320**
(`control_params.toml`). Source `desired_h` from `user_params->body_height` so
there is one height in the system.

### 3.2 Track NOMINAL 0.320, not 0.320 + residual
**The decisive choice.** If the reward tracks `pBody_des[2]` *including* the
residual, the residual is free: the policy commands 0.27, the reward follows it
there, and the Beta3 bug returns through a cheaper mechanism.

Tracking nominal makes the residual a tool the policy **pays for**, deployed only
when the survival benefit beats the tracking cost. Standard residual-RL.

### 3.3 Symmetric, heavier
Goal is *tracking*, not merely not-dying, so keep `|z - z_ref|` symmetric and
raise `base_zpos` from 0.20. (A one-sided `max(0, z_ref - z)` optimises survival
instead; rejected for this line.)

Current pressure, for scale: at z = 0.274 the policy forfeits **0.041 of 1.05
total reward = 3.9 %**. That is why it sags.

### 3.4 ADD an action-magnitude penalty — it does not exist
Verified absent. What exists today:

| term | penalises | weight |
|---|---|---|
| `kActionSmooth` | `3.0 * sum (a_i - a_prev_i)^2` — action **deltas** only | 0.10 |
| `kPhaseDelta` | only `action[23] > -1`, linear | 0.05 |
| `ctrl_cost` | `sum tau^2` at 2e-4 — **torque**, and computed, logged to `info:reward_quadctrl`, then **never added to `reward`** (`humanoid.h:466` uses `reward_result.total` alone) | dead knob |

Nothing prices how large an action is, only how fast it changes. Needed here to
keep the height residual near zero in steady state.

## 4. Training configuration

- `floating_base_weight = 50` in **both** training and evaluation. Beta1/2/3
  trained at 10 and were evaluated at 50 (`forces.py:120` ->
  `envpool.toml` -> `control_params.toml:81`), a ~2x authority mismatch.
  50 is chosen because `control_params.toml:79-80` requires both controllers to
  share the value and the WBIC baseline is validated at 50.
  **Consequence:** the policy's `Fz` commands execute at roughly half Beta1-3's
  authority, so `Fz` behaviour will not transfer and the height residual carries
  more of the load.
- **Reference height fixed at 0.320.** No randomisation this round.
- **Initial body height randomised** at reset.

## 5. Deferred

- Reference-height randomisation (now legal once `desired_h` is observed, but
  not this round).
- Per-axis force curriculum — the single `_curriculum_scale` makes axis gains
  zero-sum; still the ceiling on worst-axis robustness.
- Freeing footstep `dz` (`MdlRLCommandSource.cc:347`, hardcoded 0).

## 6. Resolved (were open)

- **`base_zpos` weight: 0.20 -> 0.35, and the height penalty scale 3.0 -> 20.0.**
  Weight alone does not fix this. The penalty is `scale * |z - z_ref|` fed
  through `exp(-p)`, and 3.0 is the scale shared with the *velocity* terms — for
  a position error in metres it is far too gentle. At Beta3's 4.6 cm sag it costs
  13 % of one term. To reach real pressure by weight alone, `base_zpos` would
  have to go past 1.6 and dominate every other term at every error level.
  Raising the scale instead concentrates the pressure at cm scale and still
  saturates on a push transient, where an unbounded penalty would be wrong.

  | | old (0.20 @ 3.0) | new (0.35 @ 20.0) |
  |---|---|---|
  | 1 cm error | 0.6 % of total | 5.1 % of total |
  | 4.6 cm error (Beta3's sag) | **2.5 %** | **16.8 %** |
  | 7 cm error (mid-push dip) | 3.6 % | 21.1 % |

  Weight sum moves 1.05 -> 1.25.

- **Action-magnitude penalty: `sum a_i^2`, weight 0.05** (new tenth reward term),
  over **24 of the 25 dims — everything except per-leg `Fz`** (5, 8, 11, 14).

  `Fz` is excluded because it has no neutral value to pull toward. It maps
  `[-1, 1] -> [0, force_z_max]`: `-1` commands 0 N, which fights body support,
  and `0` commands `force_z_max / 2` = 125 N against a 147 N robot — already
  enough to ride high (measured: a zero action rides at 0.375 m). Penalising
  `|a|` there would nominate 125 N as "free" for a reason unconnected to the
  dynamics.

  **Phase delta is also excluded**, but for an unrelated reason. First, the
  mapping, since it is easy to misremember: it is `[-1, 1] -> [0, kMaxPhaseDelta]`
  with `kMaxPhaseDelta = 2 * kDefaultPhaseDelta = 0.01`
  (`MdlCtGaitScheduler.hh:27-28`), **not** +-0.1. `theta_` advances by
  `phase_delta` every control tick, so gait period = `dt / phase_delta`:

  | action[24] | phase_delta | gait period | |
  |---|---|---|---|
  | -1.0 | 0.0000 | frozen | never steps |
  | -0.5 | 0.0025 | 0.80 s | slow |
  | -0.1 | 0.0045 | 0.44 s | **Beta3, measured 0.4433** |
  |  0.0 | 0.0050 | 0.40 s | nominal; **Beta1/Beta2, measured 0.4000** |
  | +1.0 | 0.0100 | 0.20 s | double rate |

  A slow gait is *wanted* — lower CoT, relaxed actuators — and `kPhaseDelta`
  already buys it with a linear penalty whose minimum is `a = -1`. A quadratic
  term centred on `a = 0` pulls the other way and **nearly cancels it**: moving
  `a` from 0 to -0.5 gains 0.0119 of reward from `kPhaseDelta` and loses up to
  0.0111 to `sum a^2` — a 93 % cancellation. Worse, since the penalty is
  `exp(-sum a^2)`, that marginal cost depends on how active every *other* channel
  is, so gait-rate preference would become a function of unrelated residuals.
  One dedicated, uncoupled term for gait rate.

  If a *stronger* slow-gait bias is wanted later, the two clean levers are the
  `phase_delta` weight (0.05) and `phase_delta_max` in the config (0.01, which
  sets both the fastest gait and where `a = 0` lands).

- **Checkpoint selection: the history is now kept; the selection sweep stays a
  post-hoc decision.** `PeriodicCheckpointCallback` writes `<path>_ckpt_<steps>`
  instead of overwriting one `<path>_ckpt`. This was the only decision that could
  not be deferred — checkpoints cannot be recovered after the run — and keeping
  them costs disk alone (~1 file per `--checkpoint-freq` steps). Whether to
  actually *run* the worst-axis-J50 sweep and select on it can now be decided
  after training, with the artefacts in hand. Rationale below, unchanged.

### Checkpoint selection — why it is worth doing

*What it is:* how the run decides which saved policy becomes Gamma1. Today that
is decided by the clock — whatever is in the `.zip` when training stops.

*Why the clock is the wrong judge:* reward is velocity + orientation + height +
smoothness; push recovery is not in it. The policy at 20 M steps may beat the one
at 35 M on J50 and nothing would reveal it. Beta1->Beta3 shows the drift is real:
healthy reward curves throughout, while undisturbed `mean_vx` fell
0.756 -> 0.656 -> 0.638 and ride height fell to 0.274. Reward prices those two
weakly and still allowed the slide; it prices push recovery not at all.

*Procedure:*
1. Save a checkpoint every ~2 M steps (~15 policies rather than 1).
2. Run each through the existing sweep on a coarse grid: 6 directions x 3 rungs
   x 5 runs = 90 episodes per checkpoint.
3. Per checkpoint compute J50 per direction and take the **minimum over the six**.
4. Gamma1 = `argmax` of that worst-axis J50.

Step 3 uses worst-axis because it is already the headline number for the Beta
line ("worst-axis robustness doubled, 18.3 -> 37.5"). Select on what you report.

*Cost:* ~1350 episodes, about one extra sweep, against a ~6 h retrain.

*Secondary payoff:* plotting worst-axis J50 against training steps beside
`ep_rew_mean` answers the "we trained too much" hypothesis with data. A J50 peak
at 18 M declining to 35 M would confirm it and give a thesis figure showing
reward and robustness diverging. A flat curve retires it.

*Blocker, now removed:* `PeriodicCheckpointCallback` used to write a single
`<path>_ckpt` and **overwrite it in place** — crash recovery, not history. It now
writes `<path>_ckpt_<steps>`, so the run must be started with a non-zero
`--checkpoint-freq` (≈2 M) for any of this to be possible later.

## 7. Costs

- **No warm start.** Both obs and action dims change, so the networks change
  shape: training is from scratch, and
  `data/*/quadruped_ppo_model_vecnormalize.pkl` is invalidated — regenerate.
- Touch together or they desync: `RLConstants` (`humanoid.h:32-35`),
  `FillObservation`, the mapping block (`MdlRLCommandSource.cc:313-352`),
  `MdlRLLocomotionState.cc:181-186`, and
  `evaluations/tests/test_parameter_parity.py`.

## 8. What was built (2026-09-05)

Both trees build clean; `evaluations/tests/test_parameter_parity.py` is 33/33.
**Nothing is committed.**

### envpool — `envpool/mujoco/gym/humanoid.h`
- `kActionDim` 24 -> 25, `kObservationDim` 46 -> 54, `kNumTerms` 9 -> 10.
- `FillObservation`: foot positions now written for **all four legs** (the front
  pair loop became a 4-leg loop), then `z` at index 52 and `desired_h` at 53.
- `kBaseZPos` uses a new `kPosPenaltyScale = 20.0` instead of the velocity terms'
  3.0; `base_zpos` weight 0.20 -> 0.35.
- New `ComputeActionMagnitudePenalty` + `kActionMagnitude` term at weight 0.05,
  skipping the unilateral channels (section 6).
- **`reset_body_height` deleted.** It was the third stance height in the system
  and the source of the 0.35 the reward was chasing. `UpdateRewardReferences`
  now reads `runtime_->nominalBodyHeight()` every step. The dead commented-out
  reference-randomisation block went with it.

### quadcontrol
- `RLPipelineRuntime::nominalBodyHeight()` — returns
  `user_parameters.body_height`, the same knob convex-MPC reads.
- `EnvDebugFrame` dims 24/46/9 -> 25/54/10 (the log registration already sizes
  itself from `.size()`).
- `RlDesiredVelocity` gains `height_residual` (0.0 for every non-RL path and for
  `toml_fixed`, so the baseline is untouched). Carried on the existing message
  rather than a new setter.
- `MdlRLCommandSource`: `kPolicyActionDim` 25; action 23 -> `height_residual` via
  `mapRange_` to `+-_height_residual_limit` (0.05 m default, overridable as
  `height_residual_limit`). Phase delta reads `kPolicyActionDim - 1` and moved to
  24 on its own.
- `MdlRLLocomotionState`: `pBody_des[2] = body_height + desired.height_residual`,
  and the comment claiming the two controllers share one height — false as of
  this change — now states the asymmetry instead.
- `MdlSimDriver`: `initial_height_noise` (default **0**, so every non-RL pipeline
  is bit-identical) perturbs base `z` at each `resetSimulation()`.
- `evaluations/core/trace.py`: 24 -> 25 action columns.
- New parity tests pinning 25/54/10 across all three declaration sites, and one
  asserting the reward reference is not an envpool-private constant.

### Config — `config/robots/sim/envpool_train_Gamma1.toml`
**Standalone: `%include envpool.toml` only, no Beta inheritance.** The Beta chain
was three files deep and every value in it was tuned against a different
observation space, action space, reward, and `floating_base_weight`. Inheriting
it would import decisions that no longer have a rationale. Everything Gamma1
trains against is stated in the one file:

- 0.2 / 0.8 pulse structure — matches the evaluation harness's single 0.2 s pulse.
- `external_force_max = [200, 200, 200]`, **balanced**. Beta3's 1 : 1 : 1.6
  vertical tilt existed to compensate the very height-authority defect Gamma1
  fixes in the reward and action space; carrying it forward would confound the
  result.
- **Curriculum off** (see below).
- `initial_height_noise = 0.03`.
- `floating_base_weight` deliberately **not set**, so it resolves to
  `control_params.toml`'s 50.0 — the value the baseline is validated at and the
  value `forces.py` evaluates against. Not overriding it *is* the parity fix.

### Precondition: the `_curriculum_scale` guard bug is now FIXED
`docs/controller/docs/force_curriculum_scale_bug.md` Defect A: the pulse branch multiplied
`external_force_max` by `_curriculum_scale` **with no `_curriculum_enable`
guard**, so turning the curriculum off froze the scale at `curriculum_start`
instead of removing it. Beta1 read `[40, 40, 70]` and trained against
`[12, 12, 21]`. Gamma1 turns the curriculum off, so this had to be fixed first
or Gamma1 would have silently trained at 30 % of its stated ceiling.

Guarded now (`MdlSimDriver.cc`, random-mode pulse branch). **Verified**: with the
Gamma1 config, logged `external_force_applied_world` peaks at
`[175.5, 139.1, 180.0] N` against the configured 200 N. The old behaviour would
have capped it at 60 N.

**Reproducibility consequence:** re-running `envpool_train_Beta1.toml` no longer
reproduces Beta1 — it now trains at the full `[40, 40, 70]`. Beta1's config
records this and names the substitution (`[12, 12, 21]`). Beta2/Beta3 enable the
curriculum, so they are unaffected. Already-reported results are unchanged.

### Learning rate — `--adaptive-lr` (new)
`AdaptiveLRCallback` in `train.py`: KL-adaptive learning rate, the standard for
legged-locomotion PPO (Rudin et al., CoRL 2021; RSL-RL / legged_gym). After each
update, compare measured `approx_kl` to a desired KL (default 0.01) and scale the
rate by 1.5 toward it, clamped to `[1e-6, 1e-3]`. It targets a measured problem:
at the fixed 1e-5, `approx_kl` settles near 0.003, so the policy has been taking
updates ~3x smaller than it safely could for entire runs.

Bounds `[1e-7, 1e-4]`. At the fixed 1e-5 the measured `approx_kl` is 0.003, and
KL grows roughly with the *square* of the step, so a desired 0.01 lands near
2e-5 — `LR_MAX` sits ~5x above the expected operating point, which is headroom
without room to run away.

**Why `--adaptive-lr` also moves `target_kl`.** `target_kl` aborts the remaining
epochs as soon as a minibatch exceeds `1.5 x target_kl`, so the *logged*
`approx_kl` — a mean over the minibatches that actually ran — is structurally
bounded below `1.5 x target_kl`. Set both to 0.01 and the controller's decrease
branch (`kl > 2 x desired = 0.02`) can never fire, while its increase branch
keeps firing on the truncated, hence small, mean. That is a **one-way ratchet to
`LR_MAX`, discarding a larger share of every rollout as it climbs**. So
`--adaptive-lr` moves `target_kl` out to `4 x desired_kl`: the controller
regulates inside `[0.5x, 2x]` and the early stop, now at `6 x desired`, is a
genuine backstop for pathology instead of the primary regulator.

The deeper point: these are two different responses to "that update was too big".
Early stopping discards the rest of the batch — the data is wasted and the cause
is untouched, so the next rollout hits the same wall at the same rate. The
controller shrinks the step, uses all the data, and closes the loop on the cause.
That is why RSL-RL and legged_gym carry no `target_kl` early stop at all. Nothing
is given up: `clip_range = 0.1` is the actual trust region in both cases, and
`target_kl` was only ever a second line of defence.

A manual staged schedule needs no new code — it is `--learning-rate` plus
`--continue-training`, which is how the Beta3 stage-4 fine-tune was run. If used,
stage it **high to low**; the measured `approx_kl` says 1e-5 already underfits,
so starting below it wastes the stage.

### Measured in the built runtime
Observation space `Box(..., (54,))`, action 25. With the Gamma1 overlay:

- **Spawn randomisation live:** six resets gave z = 0.329, 0.293, 0.309, 0.320,
  0.301, 0.284 (spread 4.6 cm). Under `envpool.toml` it is a constant 0.2993, so
  the default really is off.
- **`desired_h` observed as 0.320**, not 0.35. One height in the system.
- **The height residual has authority.** Zero action everywhere else, steady
  state over 100 steps:

  | residual | ride z | delta |
  |---|---|---|
  | -1.0 | 0.3356 | **-0.0397** |
  | -0.5 | 0.3566 | -0.0187 |
  | 0.0 | 0.3753 | 0 |
  | +0.5 | 0.3918 | +0.0165 |
  | +1.0 | 0.3985 | **+0.0232** |

  Monotone, 6.3 cm of realised span against a 10 cm command (ratio 0.63 at
  `floating_base_weight = 50`). Note the **upward saturation**: the second half
  of the up-command buys 0.67 cm against the first half's 1.65 cm. That is the
  kinematic ceiling arriving early, exactly as section 2 predicted — and direct
  evidence that the rejected +-0.10 bound would have been mostly unusable above
  the reference.

  The 0.3753 baseline is not a bug: a zero action commands `force_z_max / 2`
  = 125 N on each of four legs against 147 N of weight, which is the same effect
  Beta1's config documents. It is also the clearest case for the reward change —
  under the old weights sitting there cost 2.9 % of reward; it now costs 18.7 %.

## 9. Before starting the run

**Confirmed: Gamma1 trains with `--adaptive-lr`.** See section 10 for where this
PPO differs from RSL-RL's — one of those differences (`ent_coef`) has to be acted
on before the run, not after.

1. Start training against `envpool_train_Gamma1.toml` with a non-zero
   `--checkpoint-freq` (~2 M) — checkpoint history cannot be recovered later.
   Suggested: `--adaptive-lr 0.01 --learning-rate 1e-5 --force-new
   --checkpoint-freq 2000000` (the fixed rate is only the starting point; the
   controller takes it from there within `[1e-7, 1e-4]`).
2. No warm start: pass `--force-new`, and do not reuse
   `quadruped_ppo_model_vecnormalize.pkl` from any Beta run.
3. Evaluation needs **no** `QC_RL_BASE_CONFIG` override — Gamma1 trains at the
   same `floating_base_weight = 50` that `envpool.toml` already resolves. That
   was the point of the parity fix.
4. Register the trained model in `evaluations/core/controllers.py`
   (`DEFAULT_GAMMA1_MODEL` + a `Controller(...)` row) once the .zip exists;
   deliberately not added now, so the sweep does not point at a missing file.

## 10. Deltas from RSL-RL / legged_gym

The adaptive learning rate is confirmed for Gamma1. Its rule is RSL-RL's, but the
surrounding PPO is not, so these are the differences that matter. Reference
values below are the published `LeggedRobotCfgPPO` / `rsl_rl` defaults — there is
no local checkout to diff against.

### Blocking — act before the run

**`ent_coef` defaults to 0.05 and this repo's own logs record it as divergent.**
`create_ppo_model` (`common/utils.py`) sets `ent_coef=0.05`; the comment in
`train.py` records what that did: "the action std climbed 0.050 -> 0.275 against
the log_std ceiling of 0.30 over one 17 M-step run while reward fell, which is
divergence rather than exploration." RSL-RL uses **0.01**. Nothing in the code
prevents starting Gamma1 at 0.05, so **`--ent-coef` must be passed explicitly.**

This compounds with the exploration delta below: `log_std_init = -3.0` is an
initial action std of **0.050** against RSL-RL's `init_noise_std = 1.0` — a 20x
narrower start. So the entropy bonus here is doing a structurally different job
than in legged_gym, and 0.01 is a starting point to watch (`train/std`), not a
value to trust because RSL-RL uses it.

### Real, accepted

| | here | RSL-RL | consequence |
|---|---|---|---|
| LR update frequency | once per rollout | every minibatch (5 epochs x 4 minibatches = 20/rollout) | ours adapts far more slowly — 1280 gradient steps between LR moves vs ~5. The rate can only move 1.5x per rollout, so 1e-5 -> 1e-4 takes ~6 rollouts (~0.8 M steps). Sound, just sluggish; making it per-minibatch would mean overriding `PPO.train()`. |
| LR bounds | `[1e-7, 1e-4]` | `[1e-5, 1e-2]` | 100x lower. Justified: 131072 samples/rollout at `batch_size=1024` x `n_epochs=10` is 1280 gradient steps per rollout against RSL-RL's 20, so per-step rates must be far smaller. **Watch `train/adaptive_lr`:** if it pins at 1e-4, the cap is binding rather than KL, and the ceiling — not the desired KL — is what to change. |
| `max_grad_norm` | 0.1 | 1.0 | 10x tighter. While the clip is active the step is set by the clip, so KL responds more weakly to the LR than the controller assumes. Not a break — the controller still converges — but expect slower regulation. |
| KL estimator | SB3 `approx_kl`, the k3 sample estimator on log-ratios | exact analytic Gaussian KL from `mu`/`sigma` | ours is noisier, and noisiest exactly here: at std 0.05, small mean shifts give large log-ratios. The controller sees a noisier signal than RSL-RL's. |
| `target_kl` early stop | kept, moved to `4 x desired_kl` | none at all | deliberate (section 8). At 4x it backstops instead of competing. |

### Minor, deliberate, not worth changing

`clip_range` 0.1 vs 0.2 · `n_epochs` 10 vs 5 · `gamma` 0.995 vs 0.99 ·
`gae_lambda` 0.97 vs 0.95 · net `[256, 128]` Tanh vs `[512, 256, 128]` ELU ·
minibatch 1024 vs ~24 k.

### Removed
`evaluations/snapshot_checkpoints.py` — a background poller that copied the
single overwritten `model_ckpt.zip` aside under its step count. `train.py` now
writes `_ckpt_<steps>` directly, so the tool is not merely redundant: it polls a
filename that is never written again and would silently archive nothing. Deleted.
Its role in producing the Beta-era checkpoint series is recorded in
`envpool/training/2026-08-04_vertical_push_recovery.md`.

## 11. Training defaults baked in, and a smoke run (2026-09-05)

`python3 examples/train.py` with **no arguments** now runs Gamma1. Changed
defaults in `train.py`:

| flag | was | now |
|---|---|---|
| `--sim-config-path` | `envpool.toml` | `envpool_train_Gamma1.toml` |
| `--model-save-path` | `./data/current/...` | `./data/gamma1/quadruped_ppo_model` |
| `--total-timesteps` | 10 M | **40 M** (my pick — Beta1 ran 35.1 M; with 20 checkpoints a longer run is cheap insurance) |
| `--checkpoint-freq` | 0 (off) | 2 M |
| `--adaptive-lr` | opt-in | 0.01 (pass `0` to disable) |

`ent_coef` was fixed **at source** in `common/utils.py` (0.05 -> 0.01) rather than
duplicated as a CLI default, so there is one value and the known-divergent 0.05
is gone from the constructor. `--learning-rate` stays `None` -> 1e-5, which is
now only the controller's starting point.

`data/gamma1/` created on the host (the container mounts the same tree), so the
first checkpoint write cannot fail on a missing directory. `--tb-log-dir` also
points there, so every Gamma1 artefact lives under one directory.

**Run with `QUADCONTROL_PARITY_DUMP=1`.** The PARITY block
(`MdlControlParams::dumpEffectiveParameters` -> `std::cout`, env 0 only) is gated
on that variable — which is why the earlier attempt to confirm the
`floating_base_weight` mismatch from the `B_vs_Beta3` console log found nothing:
it was never set, not missing. This run is the first chance to confirm from a
live log that the training side now resolves **50**, closing that open item
before it enters the thesis.

### Smoke run — 500 k steps, throwaway path

The controller works end to end. `PeriodicCheckpointCallback` wrote
`_ckpt_{100096,200192,300288,400384,500480}` with matching `_vecnormalize.pkl`
for each; `target_kl` logged as moved to 0.04; and the `_on_rollout_start`
logger-timing assumption holds — `train/approx_kl` was readable every iteration.

| steps | adaptive_lr | approx_kl |
|---|---|---|
| 262 144 | 1.50e-05 | 0.00227 |
| 393 216 | 2.25e-05 | 0.00294 |
| 524 288 | 3.38e-05 | 0.00357 |

Rising 1.5x per rollout exactly as specified, and `approx_kl` rising with it —
which confirms the underfit diagnosis: 1e-5 really was leaving the policy short
of the desired 0.01.

### Warning — LR_MAX is likely to bind, and section 10's estimate was wrong

Over that window LR rose **3.4x** while KL rose only **1.6x**, i.e. `KL ~ lr^0.37`
— *sub*-linear, not the quadratic assumed in section 8. Extrapolating, reaching
KL 0.01 would need roughly **5e-4**, five times above `LR_MAX = 1e-4`. The rate
would then pin at the ceiling with KL settling near 0.005.

Caveat before acting on this: three points from a 500 k-step fresh policy, whose
curvature grows as it trains. The exponent is not to be trusted at 40 M.

The likely cause is section 10's `max_grad_norm = 0.1`, 10x tighter than RSL-RL's
1.0: once the gradient-norm clip binds, raising the LR scales a step whose norm
is already capped, so KL responds weakly. That is the predicted interaction,
showing up in data.

**Recommended for the first run: change nothing.** Even pinned at 1e-4 the policy
gets ~10x the effective rate it had, which is the improvement being sought.
**Then watch `train/adaptive_lr` over the first few M steps.** If it flattens at
1e-4, that is the ceiling binding rather than KL being satisfied, and the two
levers are `AdaptiveLRCallback.LR_MAX` and `max_grad_norm` — the second being the
one that actually restores the controller's authority. Neither is worth changing
speculatively before there is a curve to read.
