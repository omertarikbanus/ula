#!/bin/bash
#SBATCH -p hamsi
#SBATCH -A <account>                  # your TRUBA username
#SBATCH -N 1 -n 1 -c 28
#SBATCH --time=0-06:00:00
#SBATCH --signal=B:TERM@120           # TERM to this script 2 min before the time limit
#SBATCH -o /arf/scratch/%u/ula/logs/%x-%j.out
# Usage: sbatch -J <run> [--array=0-4] ula-train.slurm --purpose "<why>" [train.py args...]
# <run> is pi_<family>_<version> for a policy (docs/policies.md), else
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
