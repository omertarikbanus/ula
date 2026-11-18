#!/usr/bin/env bash
# Generic PPO training launcher for the ula_envs environment.
#
# Usage: experiments/train.sh <run-name> [train.py args...]
#
# The run name selects the output directory: data/<run-name>/tb for TensorBoard
# and data/<run-name>/quadruped_ppo_model for the policy. Remaining arguments
# are passed through to src/training/train.py unchanged.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: experiments/train.sh <run-name> [train.py args...]

  <run-name>   required; names data/<run-name>/ (no slashes)
  args...      passed to src/training/train.py, e.g.
               --total-timesteps 20000000 --learning-rate 1e-5 --force-new

Environment:
  SIM_CONFIG      simulator TOML (default:
                  /app/src/controller/config/robots/sim/envpool_train_v1.toml)
  CONTAINER_NAME  dev container to run in (default: ula-dev)
EOF
}

if [ "$#" -lt 1 ]; then
  usage
  exit 1
fi

RUN_NAME="$1"
shift

case "$RUN_NAME" in
  .|..|*/*)
    echo "error: run name must be a plain directory name, got '$RUN_NAME'" >&2
    usage
    exit 1
    ;;
esac

SIM_CONFIG="${SIM_CONFIG:-/app/src/controller/config/robots/sim/envpool_train_v1.toml}"

CMD=(
  python3 -u src/training/train.py
  --sim-config-path "$SIM_CONFIG"
  --tb-log-dir "data/$RUN_NAME/tb"
  --model-save-path "data/$RUN_NAME/quadruped_ppo_model"
  "$@"
)

if [ -f /.dockerenv ]; then
  cd /app
  exec "${CMD[@]}"
else
  exec docker exec -w /app "${CONTAINER_NAME:-ula-dev}" "${CMD[@]}"
fi
