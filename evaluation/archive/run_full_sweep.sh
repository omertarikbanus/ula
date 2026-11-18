#!/usr/bin/env bash
# The "ultimate" journal sweep: full uniform grid, 4 N·s steps from 4 to 72,
# all 6 directions, both controllers, 25 episodes/cell, plus a fresh no-force
# baseline. Supersedes the earlier bracketed-impulse Phase 3 entirely. Fresh
# run-dir so every cell (including noforce) is collected with the current
# binaries and has consistent tracking telemetry for both controllers.
#
# Resilient: --skip-existing on every step, so a crash/interrupt can be
# resumed by just re-running this script. Backs up a checkpoint after every
# step given the multi-hour runtime.
set -u
cd /home/tarik/ula/evaluation

RUN_DIR=20260805_alpha_vs_wbic_full4to72
MODEL=/app/data/alpha/quadruped_ppo_model.zip
GAIT=0.3560
IMPULSES="4,8,12,16,20,24,28,32,36,40,44,48,52,56,60,64,68,72"
LOG=results/${RUN_DIR}.console.log
BACKUP_ROOT=/home/tarik/ula/data/alpha/backups

backup_checkpoint() {
  local label="$1"
  local ts
  ts=$(date +%Y%m%d_%H%M%S)
  local dir="$BACKUP_ROOT/full_sweep_checkpoint_${label}_${ts}"
  mkdir -p "$dir"
  tar czf "$dir/run_snapshot.tar.gz" \
    "results/${RUN_DIR}" "results/${RUN_DIR}.console.log" 2>>"$LOG"
  sha256sum "$dir/run_snapshot.tar.gz" > "$dir/SHA256SUMS"
  echo "[full-sweep] backup checkpoint '$label' -> $dir" | tee -a "$LOG"
}

echo "[full-sweep] start $(date -Is)" | tee -a "$LOG"

echo "[full-sweep] === noforce $(date -Is) ===" | tee -a "$LOG"
python3 run.py sweep --controllers kim,ours --impulses "" --runs 25 --trace-runs 3 \
  --skip-existing --run-dir "$RUN_DIR" \
  --rl-model-ours "$MODEL"  >> "$LOG" 2>&1
rc=$?
echo "[full-sweep] === noforce exit=$rc $(date -Is) ===" | tee -a "$LOG"
if [ "$rc" -ne 0 ]; then
  echo "[full-sweep] ABORT at noforce" | tee -a "$LOG"
  exit "$rc"
fi
backup_checkpoint noforce

for dir in fwd back left right up down; do
  echo "[full-sweep] === direction=$dir $(date -Is) ===" | tee -a "$LOG"
  python3 run.py sweep --controllers kim,ours \
    --dirs "$dir" --impulses "$IMPULSES" --runs 25 --trace-runs 3 \
    --no-noforce --skip-existing \
    --run-dir "$RUN_DIR" \
    --rl-model-ours "$MODEL"    >> "$LOG" 2>&1
  rc=$?
  echo "[full-sweep] === direction=$dir exit=$rc $(date -Is) ===" | tee -a "$LOG"
  if [ "$rc" -ne 0 ]; then
    echo "[full-sweep] ABORT at direction=$dir" | tee -a "$LOG"
    exit "$rc"
  fi
  backup_checkpoint "$dir"
done

echo "[full-sweep] ALL DIRECTIONS COMPLETE $(date -Is)" | tee -a "$LOG"
