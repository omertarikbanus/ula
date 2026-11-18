#!/usr/bin/env bash
# Verify a host can run the ablation campaign. Read-only: changes nothing.
# Usage:  bash workstation/preflight.sh
#
# NOTE ON pipefail: deliberately NOT enabled. `grep -q` exits on its first
# match, which SIGPIPEs the upstream process; under `set -o pipefail` the
# pipeline then reports 141 and a negated check silently inverts. That bug made
# an earlier version of this script report "nothing running" while a 3,600
# episode collection was in flight. Every match test below counts lines with
# `grep -c` instead, which drains its input and cannot SIGPIPE.
set -uo pipefail
WS="${WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
EV="$WS/evaluation"
CT="${CT:-ula-dev}"
ok=0; bad=0
pass(){ echo "  [ok]   $1"; ok=$((ok+1)); }
fail(){ echo "  [FAIL] $1"; bad=$((bad+1)); }
chk(){ if eval "$2"; then pass "$1"; else fail "$1"; fi; }           # no pipes inside
cnt(){ # cnt "<label>" "<command>" "<pattern>" <expected: 'some'|'none'>
  local n; n=$(eval "$2" 2>/dev/null | grep -c -- "$3"); n=${n:-0}
  if { [ "$4" = some ] && [ "$n" -gt 0 ]; } || { [ "$4" = none ] && [ "$n" -eq 0 ]; }
  then pass "$1"; else fail "$1 (matches=$n)"; fi; }

echo "=== host ==="
echo "  hostname : $(hostname)"
echo "  cores    : $(nproc)"
echo "  memory   : $(free -g 2>/dev/null | awk '/^Mem:/{print $2" GB"}')"
echo "  disk free: $(df -h "$WS" 2>/dev/null | tail -1 | awk '{print $4}')"

echo "=== prerequisites ==="
chk "workspace exists at $WS"         "[ -d '$WS' ]"
chk "evaluations dir"                 "[ -d '$EV' ]"
cnt "container '$CT' running"         "docker ps --format '{{.Names}}'" "^$CT\$" some
chk "container sees /app"     "docker exec $CT test -d /app"
chk "container sees /app/src/controller" "docker exec $CT test -d /app/src/controller"
chk "simulator lock dir"              "[ -d '$WS/src/controller/data/current' ]"

echo "=== simulator binary ==="
# The campaign's `ours` cells are only comparable to the result of record if
# they run the binary that produced it. The import path is the INSTALLED copy
# inside the container; the source tree carries a separate build artifact that
# Python never loads, so hashing the wrong one silently passes.
SO="${SO:-/usr/local/lib/python3.10/dist-packages/envpool/mujoco/mujoco_gym_envpool.so}"
PINNED_SO="431313637a168865c3577692a8aeb365d744dfa7a8d3c734910df403a2e3a71f"
now_so=$(docker exec "$CT" sha256sum "$SO" 2>/dev/null | cut -d' ' -f1)
if [ "$now_so" = "$PINNED_SO" ]; then
  pass "simulator $(echo "$now_so" | cut -c1-16)... (kPRelMax 0.30, matches the campaign)"
else
  fail "simulator is ${now_so:-unreadable}, expected ${PINNED_SO:0:16}... -- results would not be comparable"
fi

echo "=== checkpoints (the paper's proposed arm, one per training seed) ==="
# The final model, NOT quadruped_ppo_model_ckpt_85016320.zip one PPO update
# earlier. The grid's unablated reference is then the very controller
# docs/EPSILON_PROPOSED_MODEL.md reports, so no "same policy" caveat is needed.
declare -A CKSUM=(
  [0]=fdc9cbee4cd5f3299910c26b77f8e51f7a47db9df2384134b6ca74a680e6e369
  [1]=606bb391e49596ac712cc5f58c35b4738bb24d4d812e4e20be21d5276b401616
  [2]=3b3d6ff5a22823560a546e0e353d35a2d4a59fbc585f4340bafd97e9824a315f
)
declare -A VNSUM=(
  [0]=dbe26118ef4ad206e24db33fe4f556b4ee5dd2198ab71b0e531e773bce013f38
  [1]=4b279d0e8d35522c93bf9ec38627c4df26daa0e7645e3d343e76d8846ac8fb5d
  [2]=9a6ae74098d4e2378ddb21ea3714f1bf203690d2347fed797f100ce65a6bbb3c
)
for s in 0 1 2; do
  f="$WS/data/epsilon_s$s/quadruped_ppo_model.zip"
  v="${f%.zip}_vecnormalize.pkl"
  if [ ! -f "$f" ] || [ ! -f "$v" ]; then
    fail "seed $s missing $f or its vecnormalize"; continue
  fi
  gm=$(sha256sum "$f" | cut -d' ' -f1); gv=$(sha256sum "$v" | cut -d' ' -f1)
  if [ "$gm" = "${CKSUM[$s]}" ] && [ "$gv" = "${VNSUM[$s]}" ]; then
    pass "seed $s  sha256 $(echo "$gm" | cut -c1-16)...  (+vecnormalize)"
  else
    fail "seed $s checkpoint or vecnormalize does not match the pinned sha256"
  fi
done

echo "=== harness flags this campaign needs ==="
for f in --seed --impulses --trace-runs --survival-only --skip-reference --nominal-speed; do
  cnt "run.py ablation supports $f" "cd '$EV' && python3 run.py ablation --help 2>&1" "$f" some
done

echo "=== nothing already running (must be clear before launching) ==="
# Authoritative test: run.py holds an flock on the simulator lock for every
# simulator-using command. Acquiring it means nothing is collecting. This
# replaces matching process names, which is unreliable -- a shell whose argv
# merely CONTAINS the pattern (an editor, a previous command, a CI wrapper)
# makes an idle machine look busy, and `grep -q` in a pipefail shell inverts
# the answer outright.
LOCK="$WS/src/controller/data/current/.simulator.lock"
if flock -n "$LOCK" -c true 2>/dev/null; then
  pass "simulator lock free (no collection in flight)"
else
  fail "simulator lock HELD -- a collection is running; owner: $(head -c 200 "$LOCK" 2>/dev/null)"
fi
cnt "no training in flight" "docker exec $CT ps -eo cmd" '[t]rain\.py' none
echo
echo "=== $ok ok, $bad failed ==="
if [ "$bad" -eq 0 ]; then echo "PREFLIGHT PASS"; else
  echo "PREFLIGHT FAIL — resolve the above before launching"; fi
exit "$bad"
