#!/bin/bash
#SBATCH -p debug
#SBATCH -C hamsi
#SBATCH -J ula-kicks
#SBATCH -N 1 -n 1 -c 28
#SBATCH --time=0-00:15:00
#SBATCH -o /arf/scratch/%u/ula/logs/%x-%j.out
# Kick test in the CPU simulator: how many of 100 robots stay up, per kick.
# Usage: sbatch -A <account> ula-kicks.slurm <run> [<run> ...]
# Each run is packed in scratch/ula/<run>.tar.gz, as ula-train-h100.slurm leaves
# it. Needs scratch/ula/ula-kicks.tgz (make kicks-bundle) and the image
# ~/images/ula-dev-latest.sif. Leaves scratch/ula/ula-kicks-<job>.tgz and the log.
set -uo pipefail
ROOT=${ROOT:-/arf/scratch/$USER/ula}
export WORK=/tmp/ula-${SLURM_JOB_ID:?}    # the node's own disk; TRUBA does not clear it
KICKS=${KICKS:-$(echo {fwd,back,left,right,up,down}:{3.0,4.0})}
export ROBOTS=${ROBOTS:-100}
if [ $# = 0 ]; then echo "error: name at least one run" >&2; exit 1; fi

trap 'cd /; rm -rf "/tmp/ula-${SLURM_JOB_ID:?}"' EXIT
mkdir -p "$WORK/app/data" "$WORK/lib" "$WORK/bin" && cd "$WORK" || exit 1
tar -xzf "$ROOT/ula-kicks.tgz" -C app || exit 1
for run in "$@"; do
  tar -xzf "$ROOT/$run.tar.gz" -C app/data "$run"/quadruped_ppo_model{.zip,_vecnormalize.pkl,_manifest.json} || exit 1
done
# evaluation/run.py starts the simulator with "docker exec ... bash -lc <command>".
# The job is already inside the image, so this stand-in runs <command> directly.
cat > bin/docker <<'EOF'
#!/bin/bash
[[ $1 == exec && $* == *" bash -lc "* ]] || { echo "docker stand-in: unknown call: $*" >&2; exit 1; }
exec bash -c "${@: -1}"
EOF
chmod +x bin/docker

export IMAGE="apptainer exec --cleanenv --no-home --bind $WORK --bind $WORK/app:/app --pwd /app
  --env PYTHONPATH=$WORK/lib --env MPLCONFIGDIR=$WORK --env PYTHONDONTWRITEBYTECODE=1
  --env PATH=$WORK/bin:/opt/venv/bin:/usr/local/bin:/usr/bin:/bin $HOME/images/ula-dev-latest.sif"
$IMAGE python3 -m zipfile -e /app/data/ula_envs.whl "$WORK/lib" || exit 1
echo "node: $(hostname), commit: $(cat app/data/COMMIT)"
# Five cores for each kick, as many kicks at a time as fit: EnvPool starts a thread
# per visible core.
export CORES=$(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)), sep=',')")
AT_ONCE=$(($(tr ',' '\n' <<< "$CORES" | wc -l) / 5))

one_kick() {    # <run> <direction> <m/s>
  local log=$WORK/$1_$2_$3.log cores
  cores=$(cut -d, -f$((5 * SLOT + 1))-$((5 * SLOT + 5)) <<< "$CORES")
  taskset -c "$cores" $IMAGE timeout 300 python3 -u evaluation/run.py sweep --controllers ours \
    --disturbance velocity --push-semantics add --force-frame body_latched_at_onset \
    --dirs "$2" --impulses "$3" --runs "$ROBOTS" --seed 100 --survival-only --no-noforce \
    --rl-model-ours "/app/data/$1/quadruped_ppo_model.zip" --run-dir "$1_$2_$3" > "$log" 2>&1 ||
    { tail -n 5 "$log" >&2; echo "$1 $2 $3 m/s: FAILED"; return 1; }
  echo "$1 $2 $3 m/s: $(sed -n 's/.*survival \(.*\)/\1/p' "$log" | tail -n 1)"
}
export -f one_kick
for run in "$@"; do for kick in $KICKS; do echo "$run ${kick%:*} ${kick#*:}"; done; done |
  xargs -P $((AT_ONCE > 0 ? AT_ONCE : 1)) -L 1 --process-slot-var=SLOT bash -c 'one_kick "$@"' _ | sort > survival.txt
status=$?
cat survival.txt
awk '$5 ~ /%$/ { sum[$1] += $5 + 0; n[$1]++ } END { for (run in n) printf "%s mean of %d kicks: %.1f%%\n", run, n[run], sum[run] / n[run] }' survival.txt

tar -czf "$ROOT/ula-kicks-$SLURM_JOB_ID.tgz" ./*.log -C app data/evaluation/results || status=1
exit $status    # not 0 if a kick or archiving failed
