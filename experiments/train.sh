#!/usr/bin/env bash
# Generic PPO training launcher for the ula_envs environment.
#
# Usage: experiments/train.sh <run-name> [train.py args...]
#
# The run name (pi_<family>_<version> for a policy, see experiments/POLICIES.md;
# YYMMDD_<campaign>_[<variant>_]s<seed> for other runs) selects the output
# directory: data/<run-name>/tb for TensorBoard and
# data/<run-name>/quadruped_ppo_model for the policy. --purpose is required.
# Remaining arguments are passed through to src/training/train.py unchanged.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: experiments/train.sh <run-name> [train.py args...]

  <run-name>   required; pi_<family>_<version> for a policy, e.g. pi_00_0100
               (experiments/POLICIES.md), or YYMMDD_<campaign>_[<variant>_]s<seed>,
               e.g. 261208_epsrepro_s0; names data/<run-name>/
  args...      passed to src/training/train.py; must include
               --purpose "<why>" (and --parent <run> to compare against one), e.g.
               --purpose "repeat epsilon" --total-timesteps 20000000 --force-new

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

if [[ ! "$RUN_NAME" =~ ^pi_[0-9]{2}_[0-9]{4}$ && ! "$RUN_NAME" =~ ^[0-9]{6}_[a-z0-9-]+(_[A-Za-z0-9-]+)?_s[0-9]+$ ]]; then
  echo "error: run name must be pi_<family>_<version> (e.g. pi_00_0100) or YYMMDD_<campaign>_[<variant>_]s<seed> (e.g. $(date +%y%m%d)_epsrepro_s0); got '$RUN_NAME'" >&2
  usage
  exit 1
fi

args=("$@")
purpose=""
for i in "${!args[@]}"; do
  case "${args[i]}" in
    --purpose) purpose="${args[i+1]-}" ;;
    --purpose=*) purpose="${args[i]#*=}" ;;
  esac
done
if [ -z "${purpose//[[:space:]]/}" ]; then
  echo "error: pass a non-empty --purpose \"<one line on why this run exists>\"" >&2
  usage
  exit 1
fi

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
