"""Delta on the shared impulse ladder, 128 episodes/cell.

Same ladder, seed, init and scoring as the principal run
(20260909_j50_ladder), so Delta's cells are paired episode-for-episode with the
WBIC / gamma5 / gamma7 cells already measured. Those are NOT re-run: the
pipeline is bit-for-bit deterministic (claim S6), and the simulator binary is
unchanged -- Delta reaches this 54-dim build through observation padding, which
is exact because its actor never reads dimensions 54-60.

Direction-major, most interesting first, so each direction is analysable as it
lands rather than after the whole job.

The noforce control cell is left ON with --skip-existing: it is written once and
skipped thereafter, which costs one cell and gives the control gate.
"""
import subprocess, sys, time

EVAL = "/home/tarik/ula/evaluation"
RUN_DIR = "20260910_delta_ladder"
RUNS, SEED = 128, 42
DELTA = "/app/data/delta_best/quadruped_ppo_model.zip"

LADDERS = {
    "left":  [10, 16, 22, 28, 34, 40, 46],
    "right": [12, 18, 24, 30, 36, 42, 48],
    "down":  [70, 80, 88, 96, 104, 112, 122],
    "up":    [30, 35, 39, 43, 47, 52, 58],
    "fwd":   [30, 38, 44, 47, 51, 57, 64],
    "back":  [45, 55, 62, 66, 71, 78, 88],
}

BASE = [sys.executable, "-u", f"{EVAL}/run.py", "sweep",
        "--candidate", f"delta={DELTA}", "--controllers", "",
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
