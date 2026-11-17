"""Left/right symmetry run: both lateral directions on ONE shared ladder.

The 20260909_j50_ladder run gave left and right disjoint impulse sets
(left 10..46, right 12..48), so no left cell shared an impulse with a right
cell and every lateral comparison rested on interpolated J50. That is the
wrong design for a symmetry question.

Five shared rungs, 18..42 N.s, bracket all three controllers' crossings
(WBIC ~21-25, policies ~34-38). Seed 42 and --no-randomize-init match the
main ladder exactly, and every cell in this protocol draws the SAME onset
schedule (verified: identical sha1 across all cells), so left episode i and
right episode i are pushed at the same gait phase. That makes the pair
McNemar-testable episode by episode, not just Fisher-testable in aggregate.

Right is re-run rather than reused from the main ladder so the pair is
generated together; it doubles as a determinism check against those cells.

Serial by necessity -- WBIC and the RL serial path both bind LogServer UDP
5500 and simulator_lock.py is non-blocking. This process is the whole queue.
"""
import subprocess, sys, time

EVAL = "/home/tarik/ula/evaluation"
RUN_DIR = "20260909_lr_symmetry"
RUNS, SEED = 128, 42
IMPULSES = "18,24,30,36,42"

X = "/app/data/gamma5_stage3/quadruped_ppo_model_ckpt_4000256.zip"
Y = "/app/evaluation/results/20260908_gamma7_curriculum/final_model.zip"

BASE = [sys.executable, "-u", f"{EVAL}/run.py", "sweep",
        "--runs", str(RUNS), "--seed", str(SEED),
        "--no-randomize-init", "--run-dir", RUN_DIR, "--skip-existing"]

t0 = time.time()
first = True
for direction in ("left", "right"):
    # runner._audit_cell_traces refuses trace_runs < 1 on any force cell;
    # the RL survival-only path skips that audit so it can use 0.
    jobs = [("WBIC", ["--controllers", "B", "--trace-runs", "1"]),
            ("RL",   ["--controllers", "X,Y", "--rl-model-X", X,
                      "--rl-model-Y", Y, "--survival-only", "--trace-runs", "0"])]
    for tag, extra in jobs:
        cmd = BASE + ["--dirs", direction, "--impulses", IMPULSES] + extra
        if not first:
            cmd.append("--no-noforce")
        first = False
        print(f"=== {tag} {direction}: {IMPULSES} N.s  (t+{(time.time()-t0)/60:.0f} min)",
              flush=True)
        r = subprocess.run(cmd, cwd=EVAL)
        if r.returncode != 0:
            print(f"!!! {tag} {direction} FAILED rc={r.returncode}", flush=True)
    print(f"--- {direction} done at t+{(time.time()-t0)/60:.0f} min", flush=True)
print(f"LR SYMMETRY COMPLETE in {(time.time()-t0)/3600:.2f} h", flush=True)
