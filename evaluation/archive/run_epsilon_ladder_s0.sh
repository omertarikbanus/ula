#!/usr/bin/env bash
# Ran verbatim as /tmp/claude-1000/eps_s0_eval.sh on 2026-09-15; committed here
# unchanged so the seed-0 ladder in results/20260914_epsilon_s0_n100 is
# reproducible. run_ours_ladder.py CANNOT reproduce it: it hardcodes --seed 42
# (line 88) and climbs adaptively, whereas the reported ladders use evaluation
# seeds 100/101/102 on the fixed 0.5-5.0 grid.
# eps_s0 final ladder, evaluation seed 100 (not the historical 42).
# Fixed 0.5-5.0 grid per ICRA_PAPER_REFERENCE.md, driven through run.py sweep
# because run_ours_ladder.py hardcodes --seed 42 and no code changes are allowed.
# run_ours_ladder.py is only a wrapper around these same two sweep calls.
set -uo pipefail
cd /home/tarik/ula/evaluation
M=/app/data/epsilon_s0/quadruped_ppo_model.zip
RD=20260914_epsilon_s0_n100
S=100
COMMON="--controllers ours --disturbance velocity --push-semantics add
        --force-frame body_latched_at_onset --seed $S --runs 100 --survival-only
        --rl-model-ours $M --dirs fwd,back,left,right,up,down --run-dir $RD"
echo "[$(date -Is)] === eps_s0 ladder, eval seed $S, fixed grid 0.5-5.0 ==="
python3 -u run.py sweep $COMMON --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5 --skip-existing
echo "[$(date -Is)] === extension 4.0-5.0 ==="
python3 -u run.py sweep $COMMON --impulses 4.0,4.5,5.0 --no-noforce --skip-existing
echo "[$(date -Is)] === SCORE ==="
python3 ladder_score.py "$RD"
echo "[$(date -Is)] === eps_s0 COMPLETE (eval seed $S) ==="
