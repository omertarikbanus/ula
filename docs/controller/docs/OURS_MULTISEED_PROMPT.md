> Commands in this document use the pre-monorepo layout (envpool/quadcontrol repos); see the root README.md for the current workflow.

# Prompt — ours arm, three seeds, v1 protocol

> **Superseded execution prompt. Do not run this recipe for the paper.** It
> predates the current 85 M-step, seeds 0/1/2 recipe and describes an obsolete
> contact/attitude interpretation of `common_fall_v1`. It is retained only as
> development history. Start with `docs/controller/docs/ICRA_PAPER_REFERENCE.md` and use
> `experiments/archive/run_ramp123.sh` for the current recipe.

Paste the block below into the Claude Code session on the machine that runs the
**ours** (learned-GRF + WBIC) arm. It replaces the earlier single-model prompt.

**Why this supersedes the run already in flight:** `v1_ours` and
`v1_ours_stage2` were trained against the **old height-band termination**. The
training environment now terminates on `common_fall_v1` — trunk contact > 1 N,
|roll| > 0.8, |pitch| > 1.0 — the same rule evaluation scores and the same rule
the rudin arm has always used (`envpool@b0e4ff4`, `quadruped_wbc.h` `IsHealthy`).
A policy optimised to hold a height band while being judged on attitude is not
the policy the paper should report, so the arm is retrained from scratch.

**Seeds.** Both arms now use seeds **1, 2, 3** so the tables line up. Each run
sets `--seed` *and* `--force-seed`: `external_force_seed` defaults to 1 in
`envpool.toml`, so without the second flag all three seeds would train against
an identical disturbance stream and the spread would be understated.

---

```
Train the "ours" (learned-GRF + WBIC) arm from scratch at three seeds against
the v1 environment, then evaluate each seed. Use THIS machine's checkout,
container and artifacts. Do not copy Git patches or files from another computer.

FIRST: git pull both repos. You need envpool >= ef0c7ea and quadcontrol >=
cb3897f. envpool b0e4ff4 is the commit that aligned training termination with
evaluation (common_fall_v1); anything trained before it must be discarded.

Record the local commit and `git status --short` for both quadcontrol and
envpool in the run report.

CONTAINER AND BUILD

- Launch the container with `make docker-run` from envpool/ (run-only). Do not
  hand-write docker run. If envpool-dev is already up, leave it up.
- Make envpool importable with `make run` from envpool/ INSIDE the container.
  Do not chase missing modules with piecemeal pip installs.
- `make run` ends by running examples/env_step.py, which may abort with
  "double free or corruption" in the QuadrupedWBC env. That is a known
  pre-existing crash in the smoke step, not a build failure: check that the
  wheel installed ("Successfully installed envpool-...") and that the .so hash
  is current, then continue.
- Confirm the .so hash is identical for all three seeds. If a rebuild changes
  the binary mid-sweep, the seeds are no longer comparable.

TRAINING — three seeds, strictly sequential

Recipe: the Gamma5 two-stage from-scratch recipe, unchanged except the seed.
Config /app/quadcontrol/config/robots/sim/envpool_train_v1.toml (velocity kick
+-1.0 m/s, ground friction 1.0, state_source = "noisy_truth"). 256 envs.

For S in 1, 2, 3 — one at a time, never concurrently:

  Stage 1 — 20M steps @ fixed 1e-5, from scratch:
    python3 examples/train.py \
      --sim-config-path /app/quadcontrol/config/robots/sim/envpool_train_v1.toml \
      --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 2000000 \
      --num-envs 256 --seed $S --force-seed $S \
      --tb-log-dir ./data/v1_ours_s$S/tb \
      --model-save-path ./data/v1_ours_s$S/quadruped_ppo_model \
      --total-timesteps 20000000 --learning-rate 1e-5 --force-new

  Seed stage 2 from stage 1's final weights (copy both files):
    cp ./data/v1_ours_s$S/quadruped_ppo_model.zip \
       ./data/v1_ours_s${S}_stage2/quadruped_ppo_model.zip
    cp ./data/v1_ours_s$S/quadruped_ppo_model_vecnormalize.pkl \
       ./data/v1_ours_s${S}_stage2/quadruped_ppo_model_vecnormalize.pkl

  Stage 2 — 10M steps @ fixed 1e-6, continuing:
    python3 examples/train.py \
      --sim-config-path /app/quadcontrol/config/robots/sim/envpool_train_v1.toml \
      --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 2000000 \
      --num-envs 256 --seed $S --force-seed $S \
      --tb-log-dir ./data/v1_ours_s${S}_stage2/tb \
      --model-save-path ./data/v1_ours_s${S}_stage2/quadruped_ppo_model \
      --total-timesteps 10000000 --learning-rate 1e-6 --continue-training

Stage 2 MUST write to its own directory. model.learn() defaults to
reset_num_timesteps=True, so its checkpoint counter restarts at 0 and would
otherwise overwrite stage 1's checkpoints at identical step numbers.

`--adaptive-lr 0` does NOT reset target_kl: it is baked into the model zip, so
pass --target-kl 0.01 on every stage.

Reference timing: one seed (both stages, 30M steps) took ~70 minutes on the
reference machine. Judge health on ep_len_mean (cap 1000) and ep_rew_mean, not
on a single early slice.

EVALUATION — one sweep per seed, after ALL THREE trainings finish

COORDINATION
- Do not run concurrently with a Kim/WBIC evaluation or any other evaluation
  using LogServer UDP 5500. Wait until the simulator lock is free. Test the
  flock itself: the lock file's JSON record goes stale and names finished runs.
- Never mix Ours data with Kim or Rudin data. One result directory per seed.

MATCHED SETTINGS (identical to the kim and rudin runs)
- Controller: ours only.
- Model per seed: /app/envpool/data/v1_ours_s${S}_stage2/quadruped_ppo_model.zip
- Results folder per seed: 20260912_ours_v1_seed${S}_n100
- Seed: 42.            (the scenario seed, NOT the training seed)
- Disturbance: velocity.   Push semantics: ADD (not set -- see below).
- Force frame: body_latched_at_onset.
- Onset phase: randomized default (-1.0).   Onset cycle: default 3.
- Directions: fwd,back,left,right,up,down.
- Runs per cell: 100.   Survival-only (vectorised); no traces.
- Include the no-kick control cell.

PUSH SEMANTICS: use --push-semantics add, NOT set. Training matches:
envpool_train_v1.toml now sets external_push_semantics = "add", so pull before
you train or your seeds will not be comparable with this machine's. This reverses the earlier
instruction and matters more than it sounds. With `set`, MdlSimDriver overwrites
all three components of base velocity with the kick vector, so on a robot
walking at 0.78 m/s a `fwd 0.5` cell BRAKES it (delta-v = -0.28), and every
lateral or vertical cell additionally zeroes forward momentum -- a `left 2.0`
cell actually applies (-0.78, +2.0, 0). One nominal magnitude therefore
delivers between 0.28 and 1.28 m/s depending on direction, and the swept
variable is not the disturbance. `add` superposes a true delta-v, so the ladder
means what its label says and directions are comparable. All three arms must
use the same semantics or none of the cross-arm numbers are valid.

DO pass --survival-only. It runs all 100 episodes at once in one vectorised
env and is much faster. It gives up archived traces and the left/right mirror
validation, and NOTHING else of value: the journal tracking, torque and CoT
columns are already structurally empty for this arm -- measured on an existing
rl_ours cell, tracking_pos_rmse_x_m, torque_rms_Nm and mechanical_cot_abs are
0/128 populated, because MdlConvexMPC never runs under an RL policy. Those
tables come from the kim arm. Drop --trace-runs: it is inert under
--survival-only.

INITIAL SEVEN-RUNG SWEEP, per seed, from <quadcontrol>/evaluations:

python3 run.py sweep \
  --controllers ours \
  --rl-model-ours /app/envpool/data/v1_ours_s${S}_stage2/quadruped_ppo_model.zip \
  --disturbance velocity \
  --push-semantics add \
  --force-frame body_latched_at_onset \
  --seed 42 \
  --dirs fwd,back,left,right,up,down \
  --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5 \
  --runs 100 \
  --survival-only \
  --run-dir 20260912_ours_v1_seed${S}_n100

EXTENSION, per seed
1. Same result directory, every direction at 4.0, 4.5 and 5.0 m/s, with
   --no-noforce --skip-existing.
2. For a direction with ANY survived=1 row at the prior rung, evaluate that
   direction alone at the next 0.5 m/s rung. Repeat until all 100 runs in that
   direction have survived=0.
3. Read survival from
   results/20260912_ours_v1_seed${S}_n100/rl_ours/<direction>_<magnitude>mps/summary.csv
   Cell names drop trailing zeros and write the point as "p": 2.5 -> fwd_2p5mps,
   4.0 -> fwd_4mps.
4. Do not exceed the simulator safety ceiling of 10.0 m/s. If survival is still
   nonzero there, stop and report it explicitly.
5. Use --skip-existing for every resumable extension command.

REPORT
Local commit and working-tree status for both repos; the .so hash used by all
three seeds; per seed the two stage directories, final ep_rew_mean and
ep_len_mean, model path, completed-cell count and any failures; and the final
stopping magnitude per direction per seed.
```

---

## What the reference machine is doing, for comparison

- **rudin**: three seeds (1, 2, 3), 4096 envs, 1500 iterations each, chained by
  `experiments/archive/run_rudin_seeds.sh`; evaluation queued behind them in
  `evaluations/run_rudin_eval.py`, results `20260912_rudin_v1_seed{1,2,3}_n100`.
- Measured there and worth knowing when the survival curves are compared: the
  rudin policy walks at base **z = 0.131 m** with no push applied, against the
  WBIC arm's 0.306 m, while tracking 0.8 m/s correctly. `GO2RoughCfg` gives the
  base-height reward a scale of 0, so nothing prices ride height. A lower CoM is
  harder to topple, so part of that arm's survival margin is ride height rather
  than control.
