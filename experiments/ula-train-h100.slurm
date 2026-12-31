#!/bin/bash
#SBATCH -p kolyoz-cuda
#SBATCH -A romer                      # an account with access to kolyoz-cuda
#SBATCH -C H100
#SBATCH -x kolyoz1,kolyoz39           # CUDA found no GPU there on 2026-12-30
#SBATCH -N 1 -n 1 -c 16
#SBATCH --gres=gpu:1
#SBATCH --time=0-00:20:00
#SBATCH -o /arf/scratch/%u/ula/logs/%x-%j.out
# Usage: sbatch -J <run> ula-train-h100.slurm --purpose "<why>" [train.py args...]
# <run> as in ula-train.slurm. Needs ~/ula-gpu.tgz (make gpu-bundle) and
# ~/images/ula-gpu.sif. Later arguments replace the settings below.
set -euo pipefail

RUN=$SLURM_JOB_NAME
if [[ ! $RUN =~ ^pi_[0-9]{2}_[0-9]{4}$ && ! $RUN =~ ^[0-9]{6}_[a-z0-9-]+(_[A-Za-z0-9-]+)?_s[0-9]+$ ]]; then
  echo "error: run name must be pi_<family>_<version> or YYMMDD_<campaign>_[<variant>_]s<seed>, got '$RUN'" >&2
  exit 1
fi
ROOT=/arf/scratch/$USER/ula
WORK=$ROOT/$RUN/code
mkdir -p "$ROOT/$RUN" "$ROOT/warp" "$HOME/runs"
mkdir "$WORK"       # fails if the run exists
tar -xzf "$HOME/ula-gpu.tgz" -C "$WORK"
export ULA_COMMIT=$(cat "$WORK/data/gpu/COMMIT") WARP_CACHE_PATH=$ROOT/warp MPLCONFIGDIR=$WORK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1

echo "node: $(hostname), GPU $SLURM_JOB_GPUS, commit: $ULA_COMMIT"
apptainer exec --nv --no-home --bind "$ROOT" --bind "$WORK" --pwd "$WORK" "$HOME/images/ula-gpu.sif" \
  python -u src/training/gpu/train.py --out "$ROOT/$RUN" --observations v3 --est-leg \
  --num-envs 4096 --n-steps 32 --batch-size 4096 --learning-rate 4e-5 \
  --std-init 0.30 --std-max 0.30 --ent-coef 0.05 --total-timesteps 85000000 "$@"

cd "$ROOT/$RUN"     # scratch is purged, home is not
tar -czf "$HOME/runs/$RUN.tar.gz" RUN.md progress.jsonl quadruped_ppo_model{.zip,_vecnormalize.pkl,_manifest.json}
