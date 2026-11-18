#!/usr/bin/env bash
# Ablation campaign runner. Blocks are independent and resumable.
#
#   bash workstation/preflight.sh                 # verify host first
#   DRY=1 bash workstation/campaign.sh all        # print commands, run nothing
#   bash workstation/campaign.sh calibrate        # measure this host
#   bash workstation/campaign.sh grid             # every seed x every arm
#   bash workstation/campaign.sh grid nominal analyse
#
# WHY VECTORISED. `--survival-only` steps all n episodes of a cell in ONE env
# pool: 0.7 s/episode against 10.6 s/episode for the traced serial path. v50
# needs survival only, so the whole grid is collected this way.
#
# WHY A CELL'S COST DOES NOT SCALE WITH n. The pool steps every episode of a
# cell simultaneously, so a cell costs roughly one episode's worth of stepping
# (EVALUATION_MAX_STEPS = 1550) whatever n is. Wall clock therefore tracks the
# number of CELLS, not the number of episodes. Halving n per seed to afford
# more seeds is close to free; it does not, on its own, make the grid faster.
#
# WHY THE GRID MAY RUN IN PARALLEL AND THE NOMINAL BLOCK MAY NOT.
#   grid    -- `--survival-only` writes `[logserver] enabled = false` into its
#              own config (core/_rl_eval.py), the per-cell force stub travels
#              to the container base64-encoded on argv (core/runner.py) rather
#              than through a shared file, and run.py:161 skips the simulator
#              lock for a survival-only run with no WBIC cell. Nothing is
#              shared between arms, so every (seed, arm) is its own process.
#   nominal -- traced, so LogServer is ON and every arm would bind UDP 5500.
#              It also takes the simulator lock. Serial, and never overlapping
#              the grid.
#
# ON MIXING MODES. An earlier version of this comment claimed the vectorised
# path ran 3-7 survival points LOWER than the traced one and that mixing them
# biased every Delta-v50. That was WRONG and is withdrawn. The three parity
# cells (0 vs 3, 50 vs 57, 20 vs 27 percent) differ by 1, 2 and 2 episodes out
# of 30, well inside binomial noise at n=30, and the two paths disagree on
# most individual episodes while landing on the same rate -- independent
# sampling from one distribution, not a shifted path.
#
# The grid still collects every arm in one mode, because one collection is
# simpler to reason about and costs nothing extra. It is not a correctness
# requirement, and no ladder needs re-collecting to mode-match another.
set -uo pipefail
WS="${WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
EV="$WS/evaluation"
MODE="${MODE:---survival-only}"
RUNS="${RUNS:-10}"
SEEDS="${SEEDS:-0 1 2}"
SEEDBASE="${SEEDBASE:-120}"
RUNGS="${RUNGS:-0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0}"
DIRS="${DIRS:-fwd,back,left,right,up,down}"
ARMS="${ARMS:-velocity footsteps height gait grf}"
# The paper's proposed arm itself, not the 85,016,320 checkpoint one PPO update
# earlier. Using it makes the grid's unablated reference the very controller the
# result of record reports, so no "treat these as the same policy" caveat is
# needed. preflight.sh pins the sha256 of this file for all three seeds.
CKPT="quadruped_ppo_model.zip"
MAXPAR="${MAXPAR:-18}"
DRY="${DRY:-0}"
cd "$EV" || exit 1
mkdir -p logs analysis

# One arm of one seed: 6 dirs x 10 rungs = 60 cells, RUNS episodes each.
# --run-dir pins the folder prefix so results land in ws_grid_s<seed>_<variant>
# with no timestamp, which is what the pooled analysis globs.
arm(){ # arm <seed> <tag> <variant flags...>
  local s="$1" tag="$2"; shift 2
  local rd="${RUNDIR:-ws_grid_s$s}"
  local cmd="python3 run.py ablation --controller ours \
--disturbance velocity --push-semantics add --force-frame body_latched_at_onset \
--dirs $DIRS --impulses $RUNGS --runs $RUNS --seed $SEEDBASE $MODE \
--run-dir $rd --skip-existing \
--rl-model-ours /app/data/epsilon_s$s/$CKPT $*"
  echo "  [s$s $tag] $(echo "$cmd" | tr -s ' ')"
  [ "$DRY" = 1 ] && return 0
  # shellcheck disable=SC2086
  $cmd > "logs/${rd}_${tag}.log" 2>&1
  echo "[$(date -Is)] s$s $tag rc=$?"
}

throttle(){ while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do sleep 2; done; }

# Reference + 5 ablated arms per seed, one ladder, one mode. Every (seed, arm)
# is an independent process; see the parallelism note in the header.
#
# --feature channels is REQUIRED alongside --reference-only: _variants() tests
# the `pulse` feature BEFORE the reference_only flag, so the default feature
# would silently collect the pulse comparison instead of the unablated arm.
block_grid(){
  local pids=() s f rc=0
  echo "[$(date -Is)] grid: seeds [$SEEDS] x $(( $(wc -w <<<"$ARMS") + 1 )) arms,"\
       "$RUNS episodes/cell, max $MAXPAR concurrent"
  for s in $SEEDS; do
    throttle; arm "$s" full --feature channels --reference-only & pids+=($!)
    for f in $ARMS; do
      throttle; arm "$s" "no_$f" --feature "$f" --skip-reference & pids+=($!)
    done
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  echo "[$(date -Is)] grid done rc=$rc"; return "$rc"
}

# Nominal cost per channel. ALWAYS traced -- CoT, torque and tracking need the
# full timeseries, which the vectorised path does not write. Serial: see header.
block_nominal(){
  local s
  for s in $SEEDS; do
    ( MODE="--trace-runs $RUNS" RUNDIR="ws_nominal_s$s" \
      arm "$s" nominal --feature channels --nominal --nominal-speed 0.7 )
  done
}

# v50 pooled over training seeds. expA_v50.py resolves ws_grid_s0_no_gait,
# ws_grid_s1_no_gait and ws_grid_s2_no_gait to the one arm `no_gait`, so their
# episodes accumulate into a single cell before the curve is fitted.
block_analyse(){
  python3 expA_v50.py --ablated 'results/ws_grid_s*_*' \
      --out analysis/ws_grid_pooled_v50.csv
  local d
  for d in results/ws_nominal_s*_*; do
    [ -d "$d" ] || continue
    python3 run.py analyse --run "$(basename "$d")" --expected-runs "$RUNS"
  done
}

# One cell, one arm, one seed: the per-cell cost on THIS host. The 0.7 s/episode
# in the header was measured on the laptop with a single process; the grid runs
# many at once, so measure before committing to a schedule.
calibrate(){
  local t0 t1 n; t0=$(date +%s)
  ( RUNGS=2.5 DIRS=fwd RUNDIR=ws_calibrate \
    arm 0 calibrate --feature channels --reference-only )
  t1=$(date +%s); n=$((t1-t0))
  # 60 cells of n seconds each is 60n seconds, i.e. n minutes per arm serial.
  echo "  ${n}s for one cell of $RUNS episodes -> $((n*1000/RUNS))ms/episode"
  echo "  one arm (60 cells) ~= ${n}min serial; $(wc -w <<<"$SEEDS")x6 arms"
  echo "  at $MAXPAR-way concurrency the grid is bounded below by ~${n}min"
}

[ $# -eq 0 ] && { sed -n '2,9p' "$0"; exit 1; }
for b in "$@"; do
  case "$b" in
    calibrate) calibrate ;;
    all) block_grid; block_nominal; block_analyse ;;
    grid|nominal|analyse) "block_$b" ;;
    *) echo "unknown block: $b"; exit 1 ;;
  esac
done
