#!/usr/bin/env bash
# Resume Phase 3 after the manual stop: fwd/back are complete for both
# controllers; left is complete for WBIC (all 5 impulses) but RL stopped
# mid left_32Ns (20/25) with left_40Ns never started. right/up/down never
# started for either controller.
#
# NOTE: bin/simulation was rebuilt since fwd/back/left ran (new RL-command
# logging), so its artifact hash changed. Any --skip-existing call that
# touches an already-complete WBIC cell would abort on that hash mismatch --
# so this script does not touch WBIC's already-done fwd/back/left cells at
# all, only the genuinely remaining work.
set -u
cd /home/tarik/ula/evaluation

RUN_DIR=20260805_alpha_vs_wbic_journal
MODEL=/app/data/alpha/quadruped_ppo_model.zip
GAIT=0.3560
LOG=results/${RUN_DIR}.phase3_resume.console.log

run_dir() {
  local dir="$1" ctrls="$2" impulses="$3"
  echo "[phase3-resume] === direction=$dir ctrls=$ctrls impulses=$impulses $(date -Is) ===" | tee -a "$LOG"
  python3 run.py sweep --controllers "$ctrls" \
    --dirs "$dir" --impulses "$impulses" --runs 25 --trace-runs 3 \
    --no-noforce --skip-existing \
    --run-dir "$RUN_DIR" \
    --rl-model-ours "$MODEL"    >> "$LOG" 2>&1
  rc=$?
  echo "[phase3-resume] === direction=$dir exit=$rc $(date -Is) ===" | tee -a "$LOG"
  if [ "$rc" -ne 0 ]; then
    echo "[phase3-resume] ABORT: $dir failed with exit $rc" | tee -a "$LOG"
    exit "$rc"
  fi
}

# left: only RL, only the two cells that weren't finished (WBIC's all 5 are done).
run_dir left X "32,40"
run_dir right B,X "8,16,28,32,40"
run_dir up B,X "24,28,32,36,52"
run_dir down B,X "44,48,56,68"

echo "[phase3-resume] all remaining directions complete $(date -Is)" | tee -a "$LOG"
