#!/usr/bin/env bash
# Low-count screen of the height arm's checkpoints: how survival and ride
# height co-evolve as the robot rises from 0.131 m to 0.304 m.
#
# 10 runs/cell, 6 directions x {1,2,3,4} m/s, plus the no-kick cell for height.
# Coarse by design: enough to rank checkpoints and see the trend, not to fit J50.
# add semantics throughout.
set -euo pipefail
cd /home/tarik/ula/evaluation 2>/dev/null || cd /home/tarik/ula/evaluation
SRC=/app/data/rudin_height_ws/v1_seed1
log() { echo "[$(date -Is)] $*"; }

for CK in 0 50 100 150 200 250 300 350 400 450 500; do
  RUN=height_screen_s1_ckpt${CK}
  log "=== checkpoint $CK ==="
  python3 run.py sweep --controllers rudin \
    --rl-model-rudin $SRC/model_${CK}.pt \
    --disturbance velocity --push-semantics add \
    --force-frame body_latched_at_onset --seed 42 \
    --dirs fwd,back,left,right,up,down --impulses 1.0,2.0,3.0,4.0 \
    --runs 10 --survival-only --run-dir $RUN --skip-existing > /dev/null 2>&1 \
    || { log "checkpoint $CK FAILED"; continue; }
  log "checkpoint $CK done"
done
log "=== SCREEN COMPLETE ==="
