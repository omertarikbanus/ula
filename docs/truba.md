# Training on TRUBA

ULA trains on TRUBA's CPU queues inside an Apptainer copy of the `ula:dev`
image: training uses no GPU, and the GPU queues take only GPU jobs. VPN, SSH,
queues and cluster rules are in the `using-truba` skill; the commands below use
its `truba` SSH alias and `~/scratch` link.

## Files on TRUBA

| Path | Content | Refresh |
|---|---|---|
| `~/ula/` | the repository, with `.git` | before each batch of runs |
| `~/ula_envs.whl` | the environment wheel | with the repository |
| `~/images/ula-dev-latest.sif` | link to the newest dev image | when `docker/Dockerfile` changes |
| `~/images/archive/` | every image, as `ula-dev-<date>_<time>.sif` | same |
| `~/ula-train.slurm` | the job script below | when the script changes |
| `~/scratch/ula/<run>/` | run output | written by jobs |
| `~/scratch/ula/logs/` | job logs | written by jobs |

## Build and upload

From `~/ula` on this machine, with `ula-dev` running. `data/` must be yours:
the container creates it as root, so take it over once with
`sudo chown -R $USER: data`.

```bash
# Image: once per Dockerfile change (needs Apptainer: sudo apt install apptainer)
STAMP=$(date +%Y-%m-%d_%H%M)
mkdir -p data/images/archive
apptainer build data/images/archive/ula-dev-$STAMP.sif docker-daemon://ula:dev
ln -sfn archive/ula-dev-$STAMP.sif data/images/ula-dev-latest.sif
rsync -aP data/images/ truba:images/

# Wheel and code: before each batch of runs
make build
docker exec ula-dev bash -lc 'cd /app && cp -f $(bazel cquery --output=files //src/rl_env:wheel 2>/dev/null | grep whl) data/ula_envs.whl'
rsync -a data/ula_envs.whl truba:ula_envs.whl
rsync -a --delete --exclude /data/ --exclude '/bazel-*' ./ truba:ula/
```

The wheel runs on TRUBA's Intel nodes because the build does not use
`-march=native`. `.git` goes along because `train.py` records git provenance.
Queued jobs read `~/ula` when they start: do not sync again until they run.

## Job script

Save as `~/ula-train.slurm` on TRUBA, set the account, and create the log
directory once with `ssh truba mkdir -p scratch/ula/logs`.

```bash
#!/bin/bash
#SBATCH -p hamsi
#SBATCH -A <account>                  # your TRUBA username
#SBATCH -N 1 -n 1 -c 28
#SBATCH --time=0-06:00:00
#SBATCH -o /arf/scratch/%u/ula/logs/%x-%j.out
# Usage: sbatch -J <run> [--array=0-4] ula-train.slurm [train.py args...]
# FROM=<run> (sbatch --export=ALL,FROM=<run>) starts from that run's policy.
set -euo pipefail

RUN=$SLURM_JOB_NAME${SLURM_ARRAY_TASK_ID:+_s$SLURM_ARRAY_TASK_ID}
ROOT=/arf/scratch/$USER/ula
OUT=$ROOT/$RUN
LIB=/tmp/ula-$SLURM_JOB_ID
mkdir -p "$OUT" "$LIB"
trap 'rm -rf "$LIB"' EXIT
if [ -n "${FROM:-}" ]; then
  cp "$ROOT/$FROM"/quadruped_ppo_model{.zip,_vecnormalize.pkl} "$OUT"/
fi

run() {
  apptainer exec --cleanenv --bind "$ROOT" --bind "$HOME/ula:/app" --pwd /app \
    --env PYTHONPATH="$LIB" "$HOME/images/ula-dev-latest.sif" "$@"
}
echo "image: $(readlink -f "$HOME/images/ula-dev-latest.sif")"
run python3 -m zipfile -e "$HOME/ula_envs.whl" "$LIB"
run python3 -u src/training/train.py \
  --sim-config-path /app/src/controller/config/robots/sim/envpool_train_v1.toml \
  --num-threads "$SLURM_CPUS_PER_TASK" \
  --tb-log-dir "$OUT/tb" --model-save-path "$OUT/quadruped_ppo_model" \
  ${SLURM_ARRAY_TASK_ID:+--seed "$SLURM_ARRAY_TASK_ID"} "$@"
```

It replaces `experiments/train.sh`, which calls `docker exec` outside Docker.
The repository is mounted at `/app` because the configs use absolute `/app`
paths. The wheel is unpacked to node-local `/tmp` because pip installs on
`/arf` are not allowed. `--num-threads` is set because EnvPool otherwise starts
one worker per core of the whole node, not of the job.

## Run

TRUBA accepts jobs only when they are submitted from under `/arf/scratch`, so
each command changes there first (`-P` resolves the `~/scratch` link to the
real path).

```bash
COMMON="--adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 1000000 --randomize-init"

# One run
ssh truba "cd -P scratch/ula && sbatch -J v1_ours ~/ula-train.slurm $COMMON --total-timesteps 20000000 --learning-rate 1e-5 --force-new"

# Five seeds: v1_ours_s0 ... v1_ours_s4, with --seed 0 ... 4
ssh truba "cd -P scratch/ula && sbatch -J v1_ours --array=0-4 ~/ula-train.slurm $COMMON --total-timesteps 20000000 --learning-rate 1e-5 --force-new"

# Recipe stages (experiments/README.md): each starts from the previous stage's policy
J=$(ssh truba "cd -P scratch/ula && sbatch --parsable -J v1_ours ~/ula-train.slurm $COMMON --total-timesteps 20000000 --learning-rate 1e-5 --force-new")
ssh truba "cd -P scratch/ula && sbatch -J v1_ours_2 -d afterok:$J --export=ALL,FROM=v1_ours ~/ula-train.slurm $COMMON --continue-training --total-timesteps 10000000 --learning-rate 1e-6"
```

Fetch a run with `rsync -a truba:scratch/ula/<run>/ data/<run>/` and open
`data/<run>/tb` in TensorBoard.

## Speed

Measured on hamsi, 28 cores (debug jobs 7150719, 7151977, 7152317): one
round of 131,072 steps takes 27.8 s (15.7 s simulation, 12.1 s learning on one
core), so 20M steps take about 71 min with `--no-parallel-mode`. Parallel mode, the
default (`experiments/README.md`), takes about 16 s a round (20M steps: about 41 min). Torch stays at one thread:
28 torch threads were tried (job 7151511) and made rounds slower. Set `--time` to about
1.5 times the expected run time.

`QuadrupedWBC-v2` (estimator pilot, debug jobs 7158021-7158024, seconds per
round; 85 M steps = 649 rounds):

| Conditions | `--no-parallel-mode` | Parallel (default) |
|---|---|---|
| B, P1, T, C0, C2, C3 | 28.8 s (5.2 h) | 16.6 s (3.0 h) |
| E1, E2 | 31.6 s (5.7 h) | 18.6 s (3.4 h) |

All eight runs: about 1,190 core-hours, or 690 in parallel mode (the default).
