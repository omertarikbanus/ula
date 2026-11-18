#!/usr/bin/env python3
"""Development range finder for one Rudin checkpoint.

This is not the final paper runner: it uses one evaluation seed and extends
each direction independently. Final collection uses the official
rudin_add_height checkpoints, a common fixed ladder, and a shared multi-seed
evaluation schedule; see docs/ICRA_PAPER_REFERENCE.md.

The pooled --survival-only path archives no rich traces. That is a speed choice,
not a structural limitation of the Rudin method; the full-log evaluator exposes
controller-specific tracking and effort signals for the nominal metrics.

Sequential execution remains necessary when LogServer UDP 5500 is enabled.
"""

from __future__ import annotations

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

SEEDS = (1, 2, 3)
HOST_RUNS = Path("/home/tarik/ula/data/rudin_unitree")
MODEL = "/app/data/rudin_unitree/v1_seed{s}/model_1500.pt"
RUN_DIR = "20260912_rudin_v1add_seed{s}_n100"
BASE_RUNGS = "0.5,1.0,1.5,2.0,2.5,3.0,3.5"
EXT_RUNGS = "4.0,4.5,5.0"
CEILING = 10.0           # simulator safety ceiling
DIRS = ("fwd", "back", "left", "right", "up", "down")
COMMON = ["--controllers", "rudin", "--disturbance", "velocity",
          "--push-semantics", "add", "--force-frame", "body_latched_at_onset",
          "--seed", "42", "--survival-only"]


def log(msg: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)


def sweep(seed: int, dirs: str, rungs: str, *extra: str) -> None:
    """One run.py sweep. Retries while the simulator lock is held elsewhere."""
    cmd = [sys.executable, "run.py", "sweep", *COMMON, "--runs", str(RUNS),
           "--rl-model-rudin", MODEL,
           "--dirs", dirs, "--impulses", rungs,
           "--run-dir", RUN_DIR, *extra]
    while True:
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if r.returncode == 0:
            sweep._retried = False
            return
        blob = (r.stdout or "") + (r.stderr or "")
        if "LockBusy" in blob or "simulator lock" in blob.lower():
            log("simulator lock busy; waiting 120 s")
            time.sleep(120)
            continue
        # One flaky cell must not kill a whole campaign. The evaluator can
        # die in native teardown after writing its data -- seen once at 18:11
        # today, minutes after a 140 GB training process exited and while the
        # kernel was still reclaiming that memory; the same cell passed first
        # try once memory was free. Pause, retry once, then give up.
        if not getattr(sweep, "_retried", False):
            sweep._retried = True
            log(f"cell failed (rc={r.returncode}); pausing 60 s and retrying once")
            time.sleep(60)
            continue
        sweep._retried = False
        log(f"FAILED rc={r.returncode}: {' '.join(cmd)}")
        log(blob[-2000:])
        raise SystemExit(1)


def survivors(seed: int, direction: str, magnitude: float) -> int | None:
    """Count survived=1 rows in a cell, or None if the cell is absent."""
    path = (R.RESULTS_DIR / RUN_DIR / "rl_rudin"
            / cell_name_for(direction, magnitude, "mps") / "summary.csv")
    if not path.exists():
        return None
    with path.open() as fh:
        return sum(int(row["survived"]) for row in csv.DictReader(fh))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="container path to the checkpoint")
    ap.add_argument("--run-dir", required=True, help="results folder name")
    ap.add_argument("--runs", type=int, default=100,
                    help="episodes per cell. The harness cannot append to a "
                         "cell (survival-only pins episode-offset to 0 and "
                         "rewrites summary.csv), so a larger value re-runs the "
                         "cell; per-episode seeds are seed+index, so the larger "
                         "sample contains the smaller one as a prefix.")
    a = ap.parse_args()
    global MODEL, RUN_DIR, RUNS
    MODEL, RUN_DIR, RUNS = a.model, a.run_dir, a.runs

    log(f"=== ladder for {a.model} -> {a.run_dir}  ({a.runs} runs/cell)")
    log(f"=== base sweep {BASE_RUNGS} (with the no-kick control cell)")
    sweep(0, ",".join(DIRS), BASE_RUNGS, "--skip-existing")
    log(f"=== extension {EXT_RUNGS}")
    sweep(0, ",".join(DIRS), EXT_RUNGS, "--no-noforce", "--skip-existing")

    stops = {}
    for d in DIRS:
        mag = 5.0
        while True:
            n = survivors(0, d, mag)
            if n is None:
                log(f"{d}: cell at {mag} m/s missing; stopping this direction")
                stops[d] = f"{mag} (cell missing)"; break
            if n == 0:
                log(f"{d}: 0/100 survived at {mag} m/s -- done")
                stops[d] = f"{mag} (0/100)"; break
            if mag >= CEILING:
                log(f"{d}: CEILING -- {n}/100 still survive at {CEILING} m/s")
                stops[d] = f"{CEILING} CEILING, {n}/100 alive"; break
            mag = round(mag + 0.5, 1)
            log(f"{d}: survivors below, climbing to {mag} m/s")
            sweep(0, d, str(mag), "--no-noforce", "--skip-existing")
    log("=== LADDER COMPLETE: " + "  ".join(f"{d}={v}" for d, v in stops.items()))


if __name__ == "__main__":
    main()
