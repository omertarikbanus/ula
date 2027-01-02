#!/bin/bash
#SBATCH -p kolyoz-cuda
#SBATCH -C H100
#SBATCH -x kolyoz1,kolyoz39           # CUDA found no GPU there on 2026-12-30
#SBATCH -N 1 -n 1 -c 16
#SBATCH --gres=gpu:1
#SBATCH --time=0-00:20:00
#SBATCH -o /arf/scratch/%u/ula/logs/%x-%j.out
# Usage: sbatch -A <account> -J <run> ula-train-h100.slurm --purpose "<why>" [train.py args...]
# <account> has access to kolyoz-cuda; <run> as in ula-train.slurm. Needs
# ~/ula-gpu.tgz (make gpu-bundle) and ~/images/ula-gpu.sif. Later arguments
# replace the settings below. With sbatch --export=ALL,CHECK=1 the GPU tests run
# first, for code that is new to a GPU.
set -euo pipefail

RUN=$SLURM_JOB_NAME
if [[ ! $RUN =~ ^pi_[0-9]{2}_[0-9]{4}$ && ! $RUN =~ ^[0-9]{6}_[a-z0-9-]+(_[A-Za-z0-9-]+)?_s[0-9]+$ ]]; then
  echo "error: run name must be pi_<family>_<version> or YYMMDD_<campaign>_[<variant>_]s<seed>, got '$RUN'" >&2
  exit 1
fi
ROOT=${ROOT:-/arf/scratch/$USER/ula}
WORK=/tmp/ula-${SLURM_JOB_ID:?}    # the node's own disk; TRUBA does not clear it
RESULT=$ROOT/$RUN.tar.gz           # all that the run leaves on /arf, besides the log
# A run that failed before its first round may be repeated under the same name.
if tar -tzf "$RESULT" "$RUN/progress.jsonl" >/dev/null 2>&1; then echo "error: $RESULT exists" >&2; exit 1; fi
mkdir -p "$ROOT/warp" "$WORK/$RUN"
# After a failure too: pack the run, then clear the node's disk. If packing
# fails, the run stays there and the job exits nonzero.
finish() {
  local rc=$?
  if tar -czf "$RESULT" -C "$WORK" "$RUN"; then
    cd / && rm -rf "/tmp/ula-${SLURM_JOB_ID:?}"
  else
    rc=1
  fi
  exit "$rc"
}
trap finish EXIT
tar -xzf "$HOME/ula-gpu.tgz" -C "$WORK"
export ULA_COMMIT=$(cat "$WORK/data/gpu/COMMIT") WARP_CACHE_PATH=$ROOT/warp MPLCONFIGDIR=$WORK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1

echo "node: $(hostname), GPU $SLURM_JOB_GPUS, commit: $ULA_COMMIT"
PYTHON=(apptainer exec --nv --no-home --bind "$ROOT" --bind "$WORK" --pwd "$WORK" "$HOME/images/ula-gpu.sif" python -u)
if [[ ${CHECK:-} ]]; then
  "${PYTHON[@]}" -m pytest -q -p no:cacheprovider --confcutdir=src/rl_env/gpu src/rl_env/gpu/test_gpu.py -k "on_the_gpu or motor"
  "${PYTHON[@]}" -m pytest -q -p no:cacheprovider --confcutdir=src/training/gpu src/training/gpu/test_ppo.py -k cuda
fi
"${PYTHON[@]}" src/training/gpu/train.py --out "$WORK/$RUN" --env-name QuadrupedWBC-v3 --obs-blocks est_leg \
  --num-envs 4096 --n-steps 32 --batch-size 4096 --learning-rate 4e-5 \
  --std-init 0.30 --std-max 0.30 --ent-coef 0.05 --total-timesteps 85000000 "$@"
if [[ " $* " == *" --terrain-course "* ]]; then
  "${PYTHON[@]}" src/training/gpu/exam.py "$WORK/$RUN"
  "${PYTHON[@]}" src/training/gpu/exam.py "$WORK/$RUN" --courses 40000 2048 --robots 1
else
  "${PYTHON[@]}" src/training/gpu/score.py "$WORK/$RUN" --robots "${SCORE_ROBOTS:-512}"
fi
