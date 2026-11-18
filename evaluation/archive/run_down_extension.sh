#!/usr/bin/env bash
# Extends the "ultimate" full sweep's `down` direction with 76/80/84 N·s to
# try to resolve WBIC's censored J50 there (100% survival through 68 N·s,
# 88% at 72 -- never crossed 50% inside the originally-tested range). Same
# run-dir, --skip-existing, so it cannot touch the 4-72 cells already done.
set -u
cd /home/tarik/ula/evaluation

RUN_DIR=20260805_alpha_vs_wbic_full4to72
MODEL=/app/data/alpha/quadruped_ppo_model.zip
GAIT=0.3560
LOG=results/${RUN_DIR}.down_extension.console.log
BACKUP_ROOT=/home/tarik/ula/data/alpha/backups

echo "[down-ext] start $(date -Is)" | tee -a "$LOG"
python3 run.py sweep --controllers kim,ours \
  --dirs down --impulses "76,80,84" --runs 25 --trace-runs 3 \
  --no-noforce --skip-existing \
  --run-dir "$RUN_DIR" \
  --rl-model-ours "$MODEL"  >> "$LOG" 2>&1
rc=$?
echo "[down-ext] exit=$rc $(date -Is)" | tee -a "$LOG"
if [ "$rc" -eq 0 ]; then
  ts=$(date +%Y%m%d_%H%M%S)
  dir="$BACKUP_ROOT/down_extension_76_84_${ts}"
  mkdir -p "$dir"
  tar czf "$dir/run_snapshot.tar.gz" "results/${RUN_DIR}" "$LOG" 2>>"$LOG"
  sha256sum "$dir/run_snapshot.tar.gz" > "$dir/SHA256SUMS"
  echo "[down-ext] backup -> $dir" | tee -a "$LOG"
fi
exit $rc
