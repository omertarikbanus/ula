#!/usr/bin/env bash
# Phase 3 of JOURNAL_EVALUATION_PLAN.md: focused disturbance evaluation.
# Six direction-specific impulse sets (selected by bracketing each
# controller's survival transition in results/20260805_alpha_vs_wbic_fast),
# run serially into the shared final run-dir already holding the Phase 2
# no-force baseline. --no-noforce so it never touches that cell again.
set -u
cd /home/tarik/ula/evaluation

RUN_DIR=20260805_alpha_vs_wbic_journal
MODEL=/app/data/alpha/quadruped_ppo_model.zip
GAIT=0.3560
LOG=results/${RUN_DIR}.phase3.console.log

declare -A IMPULSES=(
  [fwd]="32,40,44,52,56"
  [back]="36,48,52,60,64"
  [left]="8,16,28,32,40"
  [right]="8,16,28,32,40"
  [up]="24,28,32,36,52"
  [down]="44,48,56,68"
)

for dir in fwd back left right up down; do
  echo "[phase3] === direction=$dir impulses=${IMPULSES[$dir]} $(date -Is) ===" | tee -a "$LOG"
  python3 run.py sweep --controllers kim,ours \
    --dirs "$dir" --impulses "${IMPULSES[$dir]}" --runs 25 --trace-runs 3 \
    --no-noforce --skip-existing \
    --run-dir "$RUN_DIR" \
    --rl-model-ours "$MODEL"    >> "$LOG" 2>&1
  rc=$?
  echo "[phase3] === direction=$dir exit=$rc $(date -Is) ===" | tee -a "$LOG"
  if [ "$rc" -ne 0 ]; then
    echo "[phase3] ABORT: $dir failed with exit $rc, stopping before remaining directions" | tee -a "$LOG"
    exit "$rc"
  fi
done

echo "[phase3] all directions complete $(date -Is)" | tee -a "$LOG"
