"""Rudin et al. (exact unitree_rl_gym Go2 recreation) on the shared impulse ladder.

Same ladder, seed, 128 episodes/cell, nominal initialisation and scoring as the
principal run (20260909_j50_ladder) and the Delta run, so its cells pair with
the WBIC / gamma5 cells already measured. Those are not re-run.

Checkpoint: trial1_seed1 model_1500.pt (rsl_rl v1.0.2, QuadrupedPD-v1, 1500
iterations). Evaluated as legged_gym's play.py does -- actor mean, noise,
pushes and friction randomisation off -- at nominal friction, default pose at
rest, 0.8 m/s, onset after three cycles of the simulator's 0.4 s fallback phase
clock (the other RL arms' onsets land in the same 1.2-1.6 s window).
force_audit.json additionally records legged_gym's own fall rule per episode.

Direction-major, most interesting first. The noforce control cell is written
once and skipped thereafter.
"""
import subprocess, sys, time

EVAL = "/home/tarik/ula/evaluation"
RUN_DIR = "20260911_rudin_ladder"
RUNS, SEED = 128, 42
RUDIN = "/app/data/rudin_unitree/trial1_seed1/model_1500.pt"

LADDERS = {
    "fwd":   [30, 38, 44, 47, 51, 57, 64],
    "back":  [45, 55, 62, 66, 71, 78, 88],
    "left":  [10, 16, 22, 28, 34, 40, 46],
    "right": [12, 18, 24, 30, 36, 42, 48],
    "up":    [30, 35, 39, 43, 47, 52, 58],
    "down":  [70, 80, 88, 96, 104, 112, 122],
}

BASE = [sys.executable, "-u", f"{EVAL}/run.py", "sweep",
        "--controllers", "rudin", "--rl-model-rudin", RUDIN,
        "--runs", str(RUNS), "--seed", str(SEED),
        "--no-randomize-init", "--run-dir", RUN_DIR, "--skip-existing",
        "--survival-only", "--trace-runs", "0"]

t0 = time.time()
for i, (direction, rungs) in enumerate(LADDERS.items(), 1):
    cmd = BASE + ["--dirs", direction,
                  "--impulses", ",".join(str(x) for x in rungs)]
    el = time.time() - t0
    print(f"\n{'='*72}\n[{i}/{len(LADDERS)}] {direction}  "
          f"({el/60:.1f} min elapsed)\n{'='*72}", flush=True)
    r = subprocess.run(cmd, cwd=EVAL)
    if r.returncode != 0:
        print(f"!! {direction} exited {r.returncode}", flush=True)
        sys.exit(r.returncode)
print(f"\nDONE in {(time.time()-t0)/60:.1f} min", flush=True)
