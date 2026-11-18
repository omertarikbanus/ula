#!/usr/bin/env python3
"""Development range finder for a proposed-controller checkpoint.

This is not the final paper runner: it uses one evaluation seed and extends
each direction independently until survival reaches zero. Final collection
uses the same predeclared fixed ladder and evaluation-seed schedule for Kim,
Rudin, and the proposed controller; see docs/ICRA_PAPER_REFERENCE.md.

The ours counterpart of run_one_ladder.py, which does the same job for Rudin.
Protocol-matched to both: same seed (42), cells, disturbance, add semantics,
body-latched frame, randomised onset at cycle 3.

--survival-only puts the cell on the pooled path: one process, one env build,
all episodes stepped together. That is what makes a 43-cell ladder take
minutes instead of hours. It costs the traces and the journal
tracking/torque/CoT columns, exactly as it does for Rudin, so the two RL arms
stay comparable to each other. Unlike the September 12 ours ladder, it no
longer costs randomize_init: initial-condition randomisation now works on the
pooled path (QuadrupedWBCEnv::PerturbInitialState_), so these cells carry
randomize_init=true like Kim's.

The adaptive climb remains useful only for choosing the later common ladder.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import results as R  # noqa: E402
from core.forces import cell_name_for  # noqa: E402

BASE_RUNGS = "0.5,1.0,1.5,2.0,2.5,3.0,3.5"
EXT_RUNGS = "4.0,4.5,5.0"
CEILING = 10.0           # simulator safety ceiling
DIRS = ("fwd", "back", "left", "right", "up", "down")


def log(msg: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)


def sweep(common, run_dir: str, dirs: str, rungs: str, *extra: str) -> None:
    """One run.py sweep. Retries while the simulator lock is held elsewhere."""
    cmd = [sys.executable, "run.py", "sweep", *common,
           "--dirs", dirs, "--impulses", rungs,
           "--run-dir", run_dir, *extra]
    while True:
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if r.returncode == 0:
            return
        blob = (r.stdout or "") + (r.stderr or "")
        if "LockBusy" in blob or "simulator lock" in blob.lower():
            log("simulator lock busy; waiting 120 s")
            time.sleep(120)
            continue
        log(f"FAILED rc={r.returncode}: {' '.join(cmd)}")
        log(blob[-3000:])
        raise SystemExit(1)


def survivors(run_dir: str, direction: str, magnitude: float) -> int | None:
    """Count survived=1 rows in a cell, or None if the cell is absent."""
    path = (R.RESULTS_DIR / run_dir / "rl_ours"
            / cell_name_for(direction, magnitude, "mps") / "summary.csv")
    if not path.exists():
        return None
    with path.open() as fh:
        return sum(int(row["survived"]) for row in csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="container path to the checkpoint")
    ap.add_argument("--run-dir", required=True, help="results folder name")
    ap.add_argument("--runs", type=int, required=True, help="episodes per cell")
    ap.add_argument("--action-ablation", default="none",
                   choices=("none", "zero_action", "zero_grf", "no_velocity",
                            "no_footsteps", "fixed_height", "fixed_gait"),
                   help="Evaluate with this action channel forced neutral "
                        "(core/_rl_eval.py::apply_action_ablation). Use the "
                        "SAME mode the checkpoint was trained with for a "
                        "training-time-ablated model.")
    a = ap.parse_args()

    common = ["--controllers", "ours", "--disturbance", "velocity",
              "--push-semantics", "add",
              "--force-frame", "body_latched_at_onset",
              "--seed", "42", "--runs", str(a.runs), "--survival-only",
              "--rl-model-ours", a.model]
    if a.action_ablation != "none":
        common += ["--action-ablation", a.action_ablation]

    log(f"=== ladder for {a.model} -> {a.run_dir} (n={a.runs})")
    log(f"=== base sweep {BASE_RUNGS} (with the no-kick control cell)")
    sweep(common, a.run_dir, ",".join(DIRS), BASE_RUNGS, "--skip-existing")
    log(f"=== extension {EXT_RUNGS}")
    sweep(common, a.run_dir, ",".join(DIRS), EXT_RUNGS, "--no-noforce", "--skip-existing")

    stops = {}
    for d in DIRS:
        mag = 5.0
        while True:
            n = survivors(a.run_dir, d, mag)
            if n is None:
                log(f"{d}: cell at {mag} m/s missing; stopping this direction")
                stops[d] = f"{mag} (cell missing)"; break
            if n == 0:
                log(f"{d}: 0/{a.runs} survived at {mag} m/s -- done")
                stops[d] = f"{mag} (0/{a.runs})"; break
            if mag >= CEILING:
                log(f"{d}: CEILING -- {n}/{a.runs} still survive at {CEILING} m/s")
                stops[d] = f"{CEILING} CEILING, {n}/{a.runs} alive"; break
            mag = round(mag + 0.5, 1)
            log(f"{d}: survivors below, climbing to {mag} m/s")
            sweep(common, a.run_dir, d, str(mag), "--no-noforce", "--skip-existing")
    log("=== LADDER COMPLETE: " + "  ".join(f"{d}={v}" for d, v in stops.items()))


if __name__ == "__main__":
    main()
