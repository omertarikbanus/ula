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
| `~/scratch/ula/<run>/` | run output: about 8 files, see Job script | written by jobs |
| `~/scratch/ula/runs.md` | index of the runs in scratch | written by jobs |
| `~/runs/` | `<run>.tar.gz` bundle (latest attempt) and `index.md`, one row per job attempt | written by jobs |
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
#SBATCH --signal=B:TERM@120           # TERM to this script 2 min before the time limit
#SBATCH -o /arf/scratch/%u/ula/logs/%x-%j.out
# Usage: sbatch -J <run> [--array=0-4] ula-train.slurm --purpose "<why>" [train.py args...]
# <run> is pi_<family>_<version> for a policy (experiments/POLICIES.md), else
# YYMMDD_<campaign>_[<variant>_]s<seed>; with --array, without _s<seed>.
# FROM=<run> (sbatch --export=ALL,FROM=<run>) starts from that run's policy
# and is also its --parent.
set -euo pipefail

RUN=$SLURM_JOB_NAME${SLURM_ARRAY_TASK_ID:+_s$SLURM_ARRAY_TASK_ID}
if [[ ! $RUN =~ ^pi_[0-9]{2}_[0-9]{4}$ && ! $RUN =~ ^[0-9]{6}_[a-z0-9-]+(_[A-Za-z0-9-]+)?_s[0-9]+$ ]]; then
  echo "error: run name must be pi_<family>_<version> or YYMMDD_<campaign>_[<variant>_]s<seed>, got '$RUN'" >&2
  exit 1
fi
args=("$@")
purpose=""
for i in "${!args[@]}"; do
  case "${args[i]}" in
    --purpose) purpose="${args[i+1]-}" ;;
    --purpose=*) purpose="${args[i]#*=}" ;;
  esac
done
if [ -z "${purpose//[[:space:]]/}" ]; then
  echo 'error: pass a non-empty --purpose "<one line on why this run exists>"' >&2
  exit 1
fi
ROOT=/arf/scratch/$USER/ula
OUT=$ROOT/$RUN
LIB=/tmp/ula-$SLURM_JOB_ID
mkdir -p "$OUT" "$LIB"

# At job end, success or failure: pack the run into few files in scratch and
# keep one bundle and an index row in $HOME, which the scratch purge spares.
# Every step runs even if an earlier one fails.
finish() {
  set +e
  rm -rf "$LIB"
  cd "$OUT" || return
  shopt -s nullglob
  ckpts=(*_ckpt_*)
  if [ ${#ckpts[@]} -gt 0 ] && tar -cf checkpoints.tar "${ckpts[@]}"; then rm -f "${ckpts[@]}"; fi
  if [ -d tb ] && tar -cf tb.tar tb; then rm -rf tb; fi
  if grep -q '^- status: running$' RUN.md 2>/dev/null; then     # SIGKILL: train.py could not record it
    sed -i 's/^- status: running$/- status: killed/' RUN.md
  fi
  keep=()
  for f in RUN.md quadruped_ppo_model_manifest.json source.diff source_untracked.txt; do
    if [ -f "$f" ]; then keep+=("$f"); fi
  done
  if grep -q -E '^- status: (finished|interrupted)$' RUN.md 2>/dev/null; then
    for f in quadruped_ppo_model.zip quadruped_ppo_model_vecnormalize.pkl; do
      if [ -f "$f" ]; then keep+=("$f"); fi
    done
  fi
  mkdir -p "$HOME/runs"
  if [ ${#keep[@]} -gt 0 ]; then tar -czf "$HOME/runs/$RUN.tar.gz" "${keep[@]}"; fi
  # The row comes from this job's own RUN.md. ${commit:40} is " (dirty)" or empty.
  field() { sed -n "s/^- $1: //p" RUN.md 2>/dev/null | head -n 1; }
  purpose=$(field purpose); commit=$(field commit)
  row="| $RUN | $(field started | cut -c1-16) | $(field status) | ${purpose//|//} | $(field parent) | ${commit:0:7}${commit:40} |"
  if [ ! -f RUN.md ]; then row="| $RUN | - | no record | - | - | - |"; fi
  if [ ! -s "$HOME/runs/index.md" ]; then
    printf '| name | started | status | purpose | parent | commit |\n|---|---|---|---|---|---|\n' >> "$HOME/runs/index.md"
  fi
  echo "$row" >> "$HOME/runs/index.md"
}
trap finish EXIT

if [ -n "${FROM:-}" ]; then
  cp "$ROOT/$FROM"/quadruped_ppo_model{.zip,_vecnormalize.pkl} "$OUT"/
fi

APPTAINER=(apptainer exec --cleanenv --bind "$ROOT" --bind "$HOME/ula:/app" --pwd /app
  --env PYTHONPATH="$LIB" --env SLURM_JOB_ID="$SLURM_JOB_ID"
  --env SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK" "$HOME/images/ula-dev-latest.sif")
echo "image: $(readlink -f "$HOME/images/ula-dev-latest.sif")"
"${APPTAINER[@]}" python3 -m zipfile -e "$HOME/ula_envs.whl" "$LIB"
# In the background, so that TERM can be forwarded and `finish` runs only after
# train.py has saved the model and exited.
"${APPTAINER[@]}" python3 -u src/training/train.py \
  --sim-config-path /app/src/controller/config/robots/sim/envpool_train_v1.toml \
  --num-threads "$SLURM_CPUS_PER_TASK" \
  --tb-log-dir "$OUT/tb" --model-save-path "$OUT/quadruped_ppo_model" \
  ${SLURM_ARRAY_TASK_ID:+--seed "$SLURM_ARRAY_TASK_ID"} ${FROM:+--parent "$FROM"} "$@" &
child=$!
trap 'trap "" TERM; kill -TERM "$child" 2>/dev/null || true; wait "$child" || true' TERM
wait "$child"
```

It replaces `experiments/train.sh`, which calls `docker exec` outside Docker.
The repository is mounted at `/app` because the configs use absolute `/app`
paths. The wheel is unpacked to node-local `/tmp` because pip installs on
`/arf` are not allowed. `--num-threads` is set because EnvPool otherwise starts
one worker per core of the whole node, not of the job; `--cleanenv` drops the
job's environment, so `SLURM_JOB_ID` and `SLURM_CPUS_PER_TASK` are passed in
for `RUN.md`.

Records: `train.py` writes `RUN.md` and rebuilds `~/scratch/ula/runs.md` from
the runs' `RUN.md` files (`experiments/README.md`). At job end the script packs
checkpoints into `checkpoints.tar` and `tb/` into `tb.tar`, and copies a bundle
(`RUN.md`, manifest, source diff, and the final model when the run finished or
was interrupted) to `~/runs/<run>.tar.gz`, and appends a row to `~/runs/index.md`.
The index has one row per job attempt: a resubmitted name gets a second row, and
the bundle holds the latest attempt. `~/scratch` is purged after 30 days, `$HOME`
is not. The script refuses to start without a non-empty `--purpose`.

Time limit and `scancel`: Slurm sends TERM to the script (`--signal` gives it two
minutes before the limit); the script forwards it to `train.py`, which saves the
model and ends as `interrupted`, and packs only after `train.py` has exited; the job still ends non-zero, so
`afterok` dependents do not start. A
run still `running` at job end (SIGKILL) is marked `killed` in `RUN.md` and
`index.md`; its row in `runs.md` says `running` until the next run in that
directory rebuilds the table.

## Run

TRUBA accepts jobs only when they are submitted from under `/arf/scratch`, so
each command changes there first (`-P` resolves the `~/scratch` link to the
real path).

```bash
COMMON="--adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 1000000 --randomize-init"

# One run
ssh truba "cd -P scratch/ula && sbatch -J 261208_v1ours_s0 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe' --total-timesteps 20000000 --learning-rate 1e-5 --force-new"

# Five seeds: 261208_v1ours_s0 ... 261208_v1ours_s4, with --seed 0 ... 4
ssh truba "cd -P scratch/ula && sbatch -J 261208_v1ours --array=0-4 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe, five seeds' --total-timesteps 20000000 --learning-rate 1e-5 --force-new"

# Recipe stages (experiments/README.md): each starts from the previous stage's policy
J=$(ssh truba "cd -P scratch/ula && sbatch --parsable -J 261208_v1ours_s0 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe, stage 1' --total-timesteps 20000000 --learning-rate 1e-5 --force-new")
ssh truba "cd -P scratch/ula && sbatch -J 261208_v1ours_stage2_s0 -d afterok:$J --export=ALL,FROM=261208_v1ours_s0 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe, stage 2' --continue-training --total-timesteps 10000000 --learning-rate 1e-6"
```

Fetch a run with `rsync -a --exclude checkpoints.tar truba:scratch/ula/<run>/ data/<run>/`
(drop the exclude when the checkpoints are needed), then `tar -xf data/<run>/tb.tar -C data/<run>`
and open `data/<run>/tb` in TensorBoard. After the 30-day purge only
`truba:runs/<run>.tar.gz` remains: `mkdir -p data/<run> && ssh truba cat runs/<run>.tar.gz | tar -xz -C data/<run>`
puts its `RUN.md` in place, so the next `data/runs.md` rebuild lists the run.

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

Outside `debug`, hamsi and orfoz take only 56-core jobs. Epsilon recipe (v0),
parallel mode, 56 cores (debug jobs 7158937, 7158938), seconds per round:
hamsi 14.6 (9,000 steps/s; 85 M in 2.6 h, ~150 core-hours), orfoz 11.8
(11,100 steps/s; 2.1 h, ~120 core-hours). Learning on one core sets the
round, so 56 cores is only 1.1x faster than 28 on hamsi.
