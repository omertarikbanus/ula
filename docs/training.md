# Training

Train or resume a local policy with proximal policy optimization (PPO).
After [building the wheel](getting-started.md), check the launcher with a short run:

```bash
experiments/train.sh 261224_smoke_s0 --purpose "Check the training setup" \
  --total-timesteps 2048 --eval-episodes 0 --force-new
```

Expect a full PPO rollout and a model pair plus `RUN.md` in `data/261224_smoke_s0/`.
Choose another valid name for a separate run.

```bash
experiments/train.sh <run-name> --purpose "<why>" [train.py args...]
# equivalent:
make train NAME=<run-name> ARGS='--purpose "<why>" [train.py args...]'
```

The launcher runs `src/training/train.py` in `ula-dev`. `SIM_CONFIG` overrides the launcher
default `/app/src/controller/config/robots/sim/envpool_train_v1.toml`. Use `pi_<family>_<version>`
(two and four digits) for policies defined in the [catalog](policies.md), otherwise
`YYMMDD_<campaign>_[<variant>_]s<seed>`. Use one optional variant segment. The launcher and Slurm
script enforce the name and nonempty `--purpose`. `--parent` can be an adjacent run name or path.

Each run records `RUN.md`, its config/arguments and source provenance, `source.diff`,
`source_untracked.txt`, a model manifest, `tb/`, `quadruped_ppo_model.zip`, and the matching
`quadruped_ppo_model_vecnormalize.pkl` in `data/<run>/`. `train.py` rebuilds `data/runs.md` from
the individual records. Add evaluation findings under `## Result` in the run record. SIGTERM
and Ctrl-C save the model and mark the run interrupted; SIGKILL cannot save progress.

## PPO recipe and continuation

From the host, with the wheel installed:

```bash
SIM_CONFIG=/app/src/controller/config/robots/sim/envpool_train_ramp123.toml \
  experiments/train.sh 261224_epsilon_s0 --purpose "Epsilon recipe, seed 0" \
  --env-name QuadrupedWBC-v0 --seed 0 --num-envs 256 --randomize-init \
  --target-kl 0.01 --checkpoint-freq 1000000 --std-max 0.30 --std-min 0.05 \
  --ent-coef 0.05 --learning-rate 1e-5 --total-timesteps 85000000 --force-new
```

For new policies use `--std-init 0.30 --std-max 0.50 --ent-coef 0.01` instead of Epsilon's noise
settings. Epsilon starts at a noise of 0.05 and needs 30 M steps to reach 0.30. On bumps with pushes
the new settings cut falls from 18.6% to 12.1% (`pi_02_0101` in [Policies](policies.md), one seed);
without pushes slightly more robots fell on 16 cm bumps.

These options are new and still being tested on the obstacle course; all are off by default:

| Option | Effect |
|---|---|
| `--learning-rate-final` | Lowers the learning rate linearly from `--learning-rate` over the run |
| `--std-final` | Lowers the ceiling of the action noise linearly from `--std-max` over the run |
| `--privileged-critic` | The critic also sees the true ground, velocity and foot forces; the policy does not |
| `--history-frames N` | The policy also sees N past frames (20 ms apart) through a small convolutional network. After each PPO update that network is trained to predict the critic's inputs; `train/history_explains_*` is the share of their variance it predicts. Needs `--privileged-critic` |

Use independent seeds 0–2 for Epsilon, not three checkpoints of one run. SB3 collects
512 steps per environment per round, so 256 envs yield 131,072 interactions per round.
For estimator variants set the env ID and observation flags explicitly; for bumps
also select the rough TOML and bump height, and for the
[obstacle course](environments.md#rewards-termination-and-terrain) the course TOML and its three flags.
The older fixed-XY recipe is 20 M steps fresh at `1e-5`, then two 10 M continuations at `1e-6`, with random initialization, target KL
0.01 and 1 M checkpoint frequency in all three stages.

For a continuation, select `--continue-training` and retain the model ZIP **and** its matching
normalization pickle. To branch a run, copy the pair to the new run's expected basename
and pass `--parent`. `--force-new` deliberately starts a fresh model. The continuation
budget is additional training interactions. Preserve a copy of the source artifacts before
starting if you need a stable comparison; the run writes its final model at that basename.

Parallel mode is on by default; `--no-parallel-mode` selects sequential SB3. In
`src/training/common/parallel_ppo.py`, collection of the next rollout overlaps learning on the
last one. The collecting policy is one update behind, and checkpoints capture it. The learner
recomputes old log probabilities and value anchors with its current policy before training;
advantages/returns are kept, and there is no importance correction for that one-update lag.
Each rollout still receives one update. This differs from EnvPool async stepping and is not
seed-identical to sequential mode. Torch uses one thread, which is fastest for the small networks; with
`--history-frames` pass `--torch-threads 8`. `--num-threads` governs EnvPool workers.

For an offline rollout use `src/training/rollout.py --env ... --config ... --policy ... --out ...`;
it accepts a TOML `--overlay` and `--env-kw key=value`, and can compare two NPZ files via
`--compare` and `--cols` (omit `--policy` for zero actions). Use exact env/observation settings
when replaying checkpoints.

## PD baseline

The Rudin baseline uses the CPU `rsl_rl` trainer, not the SB3 launcher. From `/app`:

```bash
python3 src/training/train_unitree.py --run-dir data/rudin/v1_seed1 --seed 1 \
  --num-envs 4096 --max-iterations 1500
python3 src/training/train_unitree.py --run-dir data/rudin_add_height/v1_seed1 --seed 1 \
  --num-envs 4096 --max-iterations 500 --resume-from data/rudin/v1_seed1/model_1500.pt \
  --base-height-scale -30 --base-height-target 0.30
```

Do the same for seeds 2 and 3, each warm-starting its own checkpoint. The trainer uses
`envpool_train_rudin.toml`, writes `run_manifest.json`, TensorBoard and `.pt` checkpoints, and
refuses to overwrite a populated run directory. Reproduce both stages for a paper comparison.

## On the GPU (prototype)

`src/rl_env/gpu` holds the WBC robots of `QuadrupedWBC-v0`, `v2` and `v3` in MuJoCo Warp, and
`src/training/gpu` the same PPO in PyTorch. Controller, reward, fall rule and observation are the
code of the CPU environment. The robot has the same meshes and touches itself as there; of the lower
legs only the foot spheres touch the floor.

```bash
make gpu-library    # robot library, built in the CUDA image; needs no GPU
make gpu-image      # Python, PyTorch, Warp and MuJoCo Warp, for the V100 and newer
python3 src/training/gpu/train.py --purpose '<why>' --out data/<run> \
  --observations v3 --est-leg --std-max 0.30 --ent-coef 0.05 --total-timesteps 12000000
```

Run the last line in the image on a machine with an NVIDIA GPU; for a full run on an H100 see
[TRUBA](truba.md#on-an-h100). It writes `progress.jsonl` and the policy in the format of the CPU
trainer, which `evaluation/run.py` can score. After a change, compare the GPU with the CPU:

```bash
python3 -m pytest --confcutdir=src/rl_env/gpu src/rl_env/gpu/test_gpu.py
python3 -m pytest --confcutdir=src/training/gpu src/training/gpu/test_ppo.py
```

Only flat ground, `noisy_truth` or `truth` state and `est_leg` are there. Not yet: bumps, the course,
other observation blocks, history, privileged critic, falling learning rate and std, continuation.

## Common errors

- **Name rejected:** use two/four digits for a policy or a date/campaign/seed name with
  at most one variant. Pass a nonempty purpose.
- **Continuation starts fresh:** confirm the expected ZIP exists and `--force-new` is absent.
  Preserve and check the matching normalization pickle as well.
- **Same seed, different commands:** pin the separate command RNG as shown in
  [Getting started](getting-started.md#common-errors).
