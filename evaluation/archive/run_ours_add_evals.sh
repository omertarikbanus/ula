#!/usr/bin/env bash
# Wait out the v1 ours-add training chain, rebuild, then evaluate the final
# checkpoint twice: a fast n=30 ladder for an early read, then the full n=100.
#
# The two ladders go to SEPARATE run dirs on purpose. --skip-existing keys on
# an exact row count (results.py:213, `len(rows) != runs`), so pointing the
# n=100 pass at the n=30 directory would not top the cells up -- it would
# re-run all 100 episodes and overwrite the 30. Separate dirs keep both.
set -u
cd /home/tarik/ula/evaluation

EP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL=/app/data/v1_ours_add_stage3/quadruped_ppo_model.zip
HOSTMODEL=$EP/data/v1_ours_add_stage3/quadruped_ppo_model.zip
SO=/usr/local/lib/python3.10/dist-packages/envpool/mujoco/mujoco_gym_envpool.so
LOG=results/20260913_ours_add_v1.console.log

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# --- 1. wait for the training chain --------------------------------------
log "waiting for the v1 ours-add training chain to exit"
while docker exec ula-dev pgrep -f 'src/training/train.py' >/dev/null 2>&1; do
  sleep 60
done
log "training chain has exited"

if ! grep -q 'v1 ours-add COMPLETE' "$EP/data/v1_ours_add_console.log"; then
  log "WARNING: launcher never printed COMPLETE -- check for a failed stage"
fi
[ -f "$HOSTMODEL" ] || { log "ABORT: no stage-3 model at $HOSTMODEL"; exit 1; }
log "stage-3 model sha256: $(sha256sum "$HOSTMODEL" | cut -d' ' -f1)"

# --- 2. rebuild so one binary covers this eval and the Rudin one ----------
# quadruped_pd.h's pd_command_vx_jitter is committed but never compiled, and
# core/_rl_eval.py already passes that key -- the Rudin arm cannot run until
# this build lands. Non-fatal here: the WBC env has not changed since the
# build the ours model trained against, so a failed build still leaves a
# correct binary for THIS ladder.
OLD=$(docker exec ula-dev sha256sum $SO | cut -d' ' -f1)
log "so before: $OLD"
docker exec -w /app ula-dev bash -lc 'make run' \
  > "$EP/data/ours_add_make_run.log" 2>&1
if grep -q "Successfully installed envpool" "$EP/data/ours_add_make_run.log"; then
  NEW=$(docker exec ula-dev sha256sum $SO | cut -d' ' -f1)
  log "so after:  $NEW"
  docker exec -w /app ula-dev bash -lc \
    'python3 src/training/tests/unitree_recipe_check.py --num-envs 64' \
    > "$EP/data/ours_add_recipe_check.log" 2>&1
  if grep -q "^FAIL" "$EP/data/ours_add_recipe_check.log"; then
    log "WARNING: recipe check reported FAIL (affects the Rudin arm, not this one)"
    grep "^FAIL" "$EP/data/ours_add_recipe_check.log" | tee -a "$LOG"
  else
    log "recipe check passed"
  fi
else
  log "WARNING: build did not install -- see data/ours_add_make_run.log"
  log "continuing on the existing binary $OLD (correct for the WBC env)"
fi

# --- 3. the two ladders ---------------------------------------------------
for N in 30 100; do
  RD=20260913_ours_add_v1_n${N}
  log "=== ladder n=$N -> results/$RD ==="
  python3 run_ours_ladder.py --model "$MODEL" --run-dir "$RD" --runs "$N" \
    >> "$LOG" 2>&1
  rc=$?
  log "=== ladder n=$N exit=$rc ==="
  [ "$rc" -ne 0 ] && { log "ABORT at n=$N"; exit "$rc"; }
done

log "ALL LADDERS COMPLETE"
