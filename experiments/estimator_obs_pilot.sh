#!/usr/bin/env bash
# Sequential launcher for the 8-condition estimator-observations pilot.
# Extra arguments are appended to every run's train.py arguments.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG=src/controller/config/robots/sim/envpool_train_ramp123.toml
TOTAL_TIMESTEPS=85000000

# Follow an extra --total-timesteps override (last one wins) so the finished
# check matches train.py.
args=("$@")
for i in "${!args[@]}"; do
  case "${args[i]}" in
    --total-timesteps) TOTAL_TIMESTEPS="${args[i+1]-}" ;;
    --total-timesteps=*) TOTAL_TIMESTEPS="${args[i]#*=}" ;;
  esac
done
if [[ ! "$TOTAL_TIMESTEPS" =~ ^[0-9]+$ ]]; then
  echo "error: --total-timesteps expects a non-negative integer" >&2
  exit 1
fi

# train.py saves its model and exits 0 on Ctrl-C: stop the whole loop instead of
# starting the next run.
trap 'echo "interrupted" >&2; exit 130' INT TERM

# A run is finished when its final model reached the total; a Ctrl-C also leaves a zip.
finished() {
  [ -f "$1" ] || return 1
  local steps
  steps="$(python3 -c "import json,zipfile,sys; print(json.loads(zipfile.ZipFile(sys.argv[1]).read('data'))['num_timesteps'])" "$1" 2>/dev/null)" || return 1
  [[ "$steps" =~ ^[0-9]+$ ]] && [ "$steps" -ge "$TOTAL_TIMESTEPS" ]
}

[ -f "$ROOT/$CONFIG" ] || { echo "error: missing config $ROOT/$CONFIG" >&2; exit 1; }
ramp_line="$(grep -E '^[[:space:]]*external_force_ramp_total_steps[[:space:]]*=' "$ROOT/$CONFIG" | tail -n 1 || true)"
if [[ ! "$ramp_line" =~ ^[[:space:]]*external_force_ramp_total_steps[[:space:]]*=[[:space:]]*332031([[:space:]]*(#.*)?)?$ ]]; then
  echo "error: expected 'external_force_ramp_total_steps = 332031' in $ROOT/$CONFIG (got: ${ramp_line:-missing})" >&2
  exit 1
fi

COMMON_ARGS=(
  --env-name QuadrupedWBC-v2
  --seed 0
  --num-envs 256
  --randomize-init
  --adaptive-lr 0
  --target-kl 0.01
  --checkpoint-freq 1000000
  --std-max 0.30
  --std-min 0.05
  --ent-coef 0.05
  --learning-rate 1e-5
  --total-timesteps "$TOTAL_TIMESTEPS"
  --force-new
)

# run:obs_blocks:contact_flags
RUNS=(
  "est_B_s0::schedule"
  "est_E1_s0:est_foot:schedule"
  "est_E2_s0:est_foot,est_body:schedule"
  "est_P1_s0:true_foot:schedule"
  "est_C0_s0::none"
  "est_C2_s0::estimate"
  "est_C3_s0::truth"
  "est_T_s0:torque:schedule"
)

for entry in "${RUNS[@]}"; do
  IFS=: read -r run obs_blocks contact_flags <<< "$entry"
  zip="$ROOT/data/$run/quadruped_ppo_model.zip"
  if finished "$zip"; then
    echo "SKIP $run: data/$run/quadruped_ppo_model.zip finished"
    continue
  fi
  if [ -e "$ROOT/data/$run" ]; then
    echo "error: partial run '$run': data/$run is not a finished run (no final model, or fewer than $TOTAL_TIMESTEPS steps)" >&2
    echo "  delete data/$run and rerun this launcher" >&2
    exit 1
  fi
  obs_args=(--contact-flags "$contact_flags")
  [ -z "$obs_blocks" ] || obs_args=(--obs-blocks "$obs_blocks" "${obs_args[@]}")
  echo "=== RUN $run (obs_blocks='${obs_blocks}' contact_flags='${contact_flags}') ==="
  SIM_CONFIG="/app/$CONFIG" "$ROOT/experiments/train.sh" "$run" "${COMMON_ARGS[@]}" "${obs_args[@]}" "$@"
  finished "$zip" || { echo "error: run '$run' did not reach $TOTAL_TIMESTEPS steps; stopping" >&2; exit 1; }
done
