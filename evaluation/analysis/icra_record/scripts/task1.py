"""Task 1: shared-ladder J50 evaluation at 128 episodes/cell.

WBIC and the RL policies have so far been measured on DIFFERENT impulse ladders,
so their survival curves cannot be overlaid and J50 confidence intervals cannot
be compared. This puts every controller on one ladder per direction, chosen to
span both controllers' failure points (WBIC's J50 is far below the policy's on
left/right, and slightly below on up/down).

128 episodes/cell takes the 95% interval on a survival estimate from roughly
+-16 points to +-8, which is what a J50 CI needs to be worth quoting.

Ordering is direction-major -- WBIC then both policies, one direction at a time
-- so that each direction is a complete, analysable result as soon as it lands
rather than after the whole ~15 h job. Directions are ordered by how much they
matter to the paper: the three real wins first.

Everything is serial by necessity: WBIC and the RL serial path both bind
LogServer UDP 5500, and quadcontrol/simulator_lock.py is a NON-blocking advisory
lock, so two overlapping runs do not queue -- the second one dies. This single
process is therefore the whole queue; no waiter processes (an earlier attempt
used two, and they deadlocked because each one's command line contained the
string the other was grepping for).
"""
import subprocess, sys, time

EVAL = "/home/tarik/ula/evaluation"
RUN_DIR = "20260909_j50_ladder"
RUNS = 128
SEED = 42

# The paper's controller, and an independent seed as a second draw.
X = "/app/data/gamma5_stage3/quadruped_ppo_model_ckpt_4000256.zip"
Y = "/app/evaluation/results/20260908_gamma7_curriculum/final_model.zip"

# Seven rungs per direction, bracketing BOTH controllers' 50% crossings.
# Measured J50 (matched protocol): WBIC fwd 46.7 back 66.6 left <32 right <29
# up 39.3 down ~87; policy fwd ~47 back ~64 left 37.7 right 35.9 up 43.2 down 103.
LADDERS = {
    "left":  [10, 16, 22, 28, 34, 40, 46],
    "right": [12, 18, 24, 30, 36, 42, 48],
    "down":  [70, 80, 88, 96, 104, 112, 122],
    "up":    [30, 35, 39, 43, 47, 52, 58],
    "fwd":   [30, 38, 44, 47, 51, 57, 64],
    "back":  [45, 55, 62, 66, 71, 78, 88],
}

BASE = [sys.executable, "-u", f"{EVAL}/run.py", "sweep",
        "--runs", str(RUNS), "--seed", str(SEED),
        "--no-randomize-init", "--run-dir", RUN_DIR, "--skip-existing"]

t0 = time.time()
first = True
for direction, rungs in LADDERS.items():
    imp = ",".join(str(x) for x in rungs)
    # WBIC first: it is ~18 min/cell against ~80 s for a vectorised RL cell, so
    # it sets the pace and the policies fill in behind it.
    # runner._audit_cell_traces refuses trace_runs < 1 on any force cell:
    # every cell must archive at least one applied-force trace so that
    # delivery (or deliberate absence, for no-force) can be verified. The
    # RL survival-only path skips that audit, so it can run with 0.
    jobs = [("WBIC", ["--controllers", "B", "--trace-runs", "1"]),
            ("RL",   ["--controllers", "X,Y", "--rl-model-X", X,
                      "--rl-model-Y", Y, "--survival-only",
                      "--trace-runs", "0"])]
    for tag, extra in jobs:
        cmd = BASE + ["--dirs", direction, "--impulses", imp] + extra
        # One no-force control for the whole run, on the very first invocation.
        if not first:
            cmd.append("--no-noforce")
        first = False
        print(f"=== {tag} {direction}: {imp} N.s   (t+{(time.time()-t0)/60:.0f} min)",
              flush=True)
        r = subprocess.run(cmd, cwd=EVAL)
        if r.returncode != 0:
            # Do not abort the whole job for one bad cell: the remaining
            # directions are independent and 15 h is too long to redo.
            print(f"!!! {tag} {direction} FAILED rc={r.returncode}", flush=True)
    print(f"--- {direction} done at t+{(time.time()-t0)/60:.0f} min", flush=True)
print(f"LADDER COMPLETE in {(time.time()-t0)/3600:.1f} h", flush=True)
