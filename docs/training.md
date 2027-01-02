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
| `--history-frames N` | The policy also sees N past frames (40 ms apart) through a small convolutional network. After each PPO update that network is trained to predict the critic's inputs; `train/history_explains_*` is the share of their variance it predicts. Needs `--privileged-critic` |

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

## On the GPU

`src/rl_env/gpu` simulates the robots of `QuadrupedWBC-v0`, `v2` and `v3` in MuJoCo Warp, and
`src/training/gpu` is the same PPO in PyTorch. Controller, force estimates, reward, fall rule and
observation are the code of the CPU environment. On TRUBA see [On an H100](truba.md#on-an-h100). On a
machine with an NVIDIA GPU, V100 or newer:

```bash
make gpu-library    # robot library, built in the CUDA image; needs ula-dev running, but no GPU
make gpu-image      # Python, PyTorch, Warp and MuJoCo Warp
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e ULA_COMMIT=$(git rev-parse HEAD) \
  -v $PWD:/app -w /app ula:gpu python3 src/training/gpu/train.py --purpose '<why>' --out data/<run> \
  --env-name QuadrupedWBC-v3 --obs-blocks est_leg --batch-size 4096 --learning-rate 4e-5 \
  --std-max 0.30 --ent-coef 0.05 --total-timesteps 85000000
```

It writes `RUN.md`, `progress.jsonl` with one line per round, and the policy in the format of the CPU
trainer, which `evaluation/run.py` can score. The kicks grow over the whole run; for a shorter test add
`--ramp-steps 85000000`, or they come too early. `--learning-rate-final` and `--std-final` anneal the
learning rate and action-noise cap linearly over the run; `--checkpoint-freq 0` disables intermediate
checkpoints. Training stops if the simulator loses contacts.

### Policies that sense contact and disturbance forces

The options are those of the CPU trainer; [Observations](environments.md#observations) has the details.

| Option | What the policy observes |
|---|---|
| `--obs-blocks=` | No force inputs (schedule contact flags; default) |
| `--obs-blocks est_leg` | The ground's force on each foot, estimated from that leg alone |
| `--obs-blocks est_foot,est_body` | The ground's force on each foot and the disturbance force on the body, estimated together |
| `--contact-flags estimate` | Contacts from the estimated forces instead of the gait schedule |
| `--obs-blocks true_foot`, `--contact-flags truth` | The simulator's own values, as the upper limit |

Train from scratch when you switch a block on: in the normalisation of an old policy an input that was
always zero has almost no spread, so any force lands on its limit. For bumps add
`--terrain-max-height 0.16 --n-steps 64 --std-max 0.50 --ent-coef 0.01`; every robot has a level from
flat ground to 16 cm, as in the CPU [environment](environments.md#rewards-termination-and-terrain), and
64-step rounds close the hard downward-kick gap (family `04` in [Policies](policies.md)).

### Score a policy

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/app -w /app ula:gpu \
  python3 src/training/gpu/score.py data/<run>
```

About a minute per policy, for those of the CPU trainer too. It prints how many robots stay up after one
kick of 3 or 4 m/s in each direction, how many fall in 10 s on flat ground, 12 cm and 16 cm bumps with
random kicks, and writes `score.json`. The kicks agree with `evaluation/run.py` within about ten points
per direction. Results for a paper come from `evaluation/`.

### Obstacle courses

```bash
... train.py --terrain-course --env-name QuadrupedWBC-v2 --obs-blocks est_foot,est_body --swing-curve-action \
  --swing-height-start 0.21 --privileged-critic --mirror --n-steps 64 --batch-size 4096 --learning-rate 1.2e-4 \
  --learning-rate-final 1.2e-5 --std-max 0.30 --std-final 0.15 --ent-coef 0.01 --total-timesteps 85000000
... exam.py data/<run>
```

The obstacles are those of the [exam](evaluation.md#obstacle-course-exam), in random order with 1 m between
them, all built from boxes: the contacts are then exact, but not those of the CPU's height field. Each level
from 0 to 10 has 64 courses that repeat sideways; the exam is at level 8. In every other course the blocks come
twice, first and third, as they are the hardest to cross. A robot has one level for the whole
course, with the rule of the bumps, except that a random level from 5 up follows the top one. It starts on a
random level, and its episodes last 20 s. Its simulated world holds only the 40 boxes
nearest to it. Instead of the kicks of the TOML file there are none in the first half of the run, then one
every 10 s up to 1 m/s on average. A tenth of the robots stays on level ground and is kicked every 3 s, up to
1 m/s at first and 3 m/s at the end. `--swing-height-start 0.21` starts with high steps: from 15 cm the
policies never learned to lift the feet over a 15 cm step. `--swing-curve-action` gives every leg its own swing;
`--swing-height-action` is one height for all. `--mirror` makes the policy its own left-right mirror image, so that
every sample teaches both sides; the saved policy is an ordinary one with layers twice as wide. It took a run of 85 M
steps from 73% to 84% of the exam, as far as ten times the steps without it, and 200 M steps (35 minutes) lead to 92%,
more steps no further.

`--energy-cost 4e-4` takes that much reward per W of the motors' power, about 7% at the 160 W of today's policies.
`--history-frames 50` adds the last 2 s, without `--mirror`. With `--privileged-actor` the policy sees the true ground
and forces, to compare with a blind one. Neither helped at 85 M steps without `--mirror`. `--start-from data/<run>` goes on with the policy
of an earlier run, with new action noise and without Adam's state; for TRUBA pack it with `make gpu-bundle START=<run>`.

### Checks

```bash
make cuda-check     # compiles include/control/core headers with nvcc; needs no GPU
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -v $PWD:/app -w /app ula:gpu python3 -m pytest -o cache_dir=/tmp/.pytest_cache \
  --confcutdir=src/rl_env/gpu src/rl_env/gpu
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -v $PWD:/app -w /app ula:gpu python3 -m pytest -o cache_dir=/tmp/.pytest_cache \
  --confcutdir=src/training/gpu src/training/gpu
```

They check walking, flight, forces and contacts, the GPU build of the robot library against its CPU build,
and PPO against stable-baselines3. Without `--gpus all` the parts that need a GPU are skipped.
`test_ground.py` checks the bumps on the CPU.

### Differences from the CPU environment

- Of the lower legs only the foot spheres touch the floor and the bumps, but the whole leg touches the
  obstacle courses. The meshes' hulls have 128 corners. A loaded foot sinks in by 4 mm instead of 1 mm.
  This made no difference to the survival of kicks.
- The bumps stay the same for a whole run, with 32 start squares per level, and the robots start on random
  levels instead of on flat ground. In MuJoCo Warp 3.11 some contacts with bumps are too deep: the peaks of
  the true foot force are higher, and on 16 cm bumps the robots fall more often than in MuJoCo
  ([Open issues](open-issues.md#training-and-environments)), on flat ground and 12 cm bumps as often.
- The same seed does not repeat a run exactly.

## Common errors

- **Name rejected:** use two/four digits for a policy or a date/campaign/seed name with
  at most one variant. Pass a nonempty purpose.
- **Continuation starts fresh:** confirm the expected ZIP exists and `--force-new` is absent.
  Preserve and check the matching normalization pickle as well.
- **Different seeds, same commands:** a config sets `policy_random_seed`, see
  [Getting started](getting-started.md#common-errors).
