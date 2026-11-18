#!/usr/bin/env bash
# Staged evaluation of the add-trained exact arm: 10 runs/cell, then 100.
#
# The harness cannot append episodes to a cell -- survival-only pins
# episode-offset to 0 and rewrites summary.csv -- so each stage re-runs the
# cell at the larger count. Per-episode seeds are seed+index, so the bigger
# sample CONTAINS the smaller one: the stages are nested, not independent.
# Cost is about 1.8x a single n=100 pass, bought for an early read.
#
# No commits. Nothing here touches git.
set -euo pipefail
cd /home/tarik/ula/evaluation
MODEL=/app/data/rudin_add/v1_seed1/model_1500.pt
RUN=20260913_rudin_add_seed1
log() { echo "[$(date -Is)] $*"; }

log "waiting for training to finish"
while pgrep -f "[t]rain_unitree.py" > /dev/null; do sleep 60; done
if [ ! -f /home/tarik/ula/data/rudin_add/v1_seed1/model_1500.pt ]; then
  log "NO model_1500.pt -- training did not complete; not evaluating"; exit 1
fi
log "training complete"

for N in 10 100; do
  log "=== STAGE n=$N ==="
  python3 -u run_one_ladder.py --model $MODEL --run-dir ${RUN}_n${N} --runs $N 2>&1 \
    | sed "s/^/  n=$N| /"
  log "=== STAGE n=$N COMPLETE ==="
done
log "=== STAGED EVALUATION COMPLETE (10 then 100) ==="
