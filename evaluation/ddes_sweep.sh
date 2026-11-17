#!/usr/bin/env bash
# ddes_sweep.sh — measure d_des across a run's archived checkpoints.
#
# Training reward and episode length cannot be compared across runs here: the
# disturbance regime differs between them, so an easier environment raises both
# without any learning having happened. The evaluation pulse is identical for
# every checkpoint (180 N for 0.2 s), so d_des under it is the one number that
# is comparable across checkpoints AND across runs.
#
# Usage: ddes_sweep.sh <run_dir> <eval_base_config> <out_prefix> [step ...]
set -uo pipefail

RUN_DIR=$1; BASE_CFG=$2; PREFIX=$3; shift 3
CKPT_DIR="$RUN_DIR/checkpoints"
CONTAINER_DIR="/app/data/$(basename "$RUN_DIR")/checkpoints"

for want in "$@"; do
  # Nearest archived checkpoint at or below the requested step.
  ck=$(ls "$CKPT_DIR"/step_*.zip 2>/dev/null \
       | awk -v w="$want" -F'step_|\\.zip' '$2+0 <= w+0' | tail -1)
  [ -z "$ck" ] && { echo "no checkpoint <= $want"; continue; }
  name=$(basename "$ck")
  tag="${PREFIX}_$(echo "$name" | sed 's/step_//;s/\.zip//')"
  [ -d "results/$tag" ] && { echo "skip $tag (exists)"; continue; }
  echo "=== $name -> $tag ==="
  QC_RL_BASE_CONFIG="$BASE_CFG" timeout 900 python3 run.py sweep \
    --controllers ours --dirs down --impulses 36 --runs 3 \
    --rl-model-ours "$CONTAINER_DIR/$name" \
    --run-dir "$tag" --test-name "$tag" --no-randomize-init 2>&1 \
    | grep -E "survival" | tail -2
done

echo
python3 ddes_curve.py results/"${PREFIX}"_* 2>/dev/null
