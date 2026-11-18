#!/usr/bin/env bash
# Staged evaluation of the add-trained HEIGHT arm: 10 runs/cell, then 100.
# Starts the moment its training finishes. No commits, nothing chained after.
set -euo pipefail
cd /home/tarik/ula/evaluation
MODEL=/app/data/rudin_add_height/v1_seed1/model_500.pt
HOSTMODEL=/home/tarik/ula/data/rudin_add_height/v1_seed1/model_500.pt
RUN=20260913_rudinaddheight_seed1
log() { echo "[$(date -Is)] $*"; }

log "waiting for the height training to finish"
while pgrep -f "[t]rain_unitree.py --run-dir data/rudin_add_height" > /dev/null; do sleep 30; done
# Any other ladder still running gets to finish first: the simulator lock is a
# singleton and two sweeps would contend for it.
while pgrep -f "[r]un_one_ladder.py" > /dev/null; do sleep 30; done
[ -f "$HOSTMODEL" ] || { log "NO model_500.pt -- training did not complete"; exit 1; }
log "height training complete"

for N in 10 100; do
  log "=== STAGE n=$N ==="
  python3 -u run_one_ladder.py --model $MODEL --run-dir ${RUN}_n${N} --runs $N 2>&1 | sed "s/^/  n=$N| /"
  log "=== STAGE n=$N COMPLETE ==="
done
log "=== HEIGHT-ADD STAGED EVALUATION COMPLETE ==="
