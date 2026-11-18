#!/usr/bin/env python3
"""Aggregate one fixed-rung ladder into a single comparable score.

Fixed rung set on purpose: the climbing ladder in run_ours_ladder.py stops at
each direction's first zero, so its cell set depends on the policy and its
totals are not comparable between checkpoints. This scores the SAME 61 cells
every time.
"""
import csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import results as R  # noqa: E402

DIRS = ("fwd", "back", "left", "right", "up", "down")
RUNGS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)


def cell(d, m):
    return f"{d}_{f'{m:g}'.replace('.', 'p')}mps"


def counts(p):
    if not p.exists():
        return None
    rows = list(csv.DictReader(p.open()))
    if not rows:
        return None
    return sum(int(r["survived"]) for r in rows), len(rows)


def main(run_dir):
    base = R.RESULTS_DIR / run_dir / "rl_ours"
    surv = tot = 0
    per = {}
    missing = []
    for d in DIRS:
        s = t = 0
        for m in RUNGS:
            c = counts(base / cell(d, m) / "summary.csv")
            if c is None:
                missing.append(cell(d, m)); continue
            s += c[0]; t += c[1]
        per[d] = (s, t)
        surv += s; tot += t
    nf = counts(base / "noforce" / "summary.csv")
    print(f"run_dir {run_dir}")
    for d in DIRS:
        s, t = per[d]
        print(f"  {d:<6} {s:5d}/{t:<5d} {100*s/t if t else 0:5.1f}%")
    print(f"  noforce {nf[0] if nf else '?'}/{nf[1] if nf else '?'}")
    if missing:
        print(f"  MISSING {len(missing)} cells: {','.join(missing[:8])}...")
    print(f"SCORE {surv}/{tot} {100*surv/tot if tot else 0:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
