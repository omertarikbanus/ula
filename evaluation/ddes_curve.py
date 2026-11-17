#!/usr/bin/env python3
"""
ddes_curve.py — d_des across a checkpoint series, averaged over traces.

d_des is how much extra vertical force the controller COMMANDS when pushed:
peak commanded force in the window after onset, minus the undisturbed mean.
It isolates the policy's decision from the outcome, which matters because the
realised force can look right for the wrong reason -- WBIC's feedback produces
a large late force even when the feedforward never reacted at all.

Reference points under a 180 N down-push:
    WBIC             +201 N   (MPC replans the feedforward)
    RL model X         +6.6 N (force head never left initialisation)

Read one trace per checkpoint and the number moves by up to 1.2 N depending on
where in the trot cycle the push lands, which is the same size as the early
differences between runs. This averages every trace in each cell and reports
the spread so a difference can be told apart from gait phase.

Usage:  ddes_curve.py <results_dir>...    # each holding rl_X/down_*/trace_run*.csv
"""

from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from force_response import analyse  # noqa: E402


def cell_stats(cell: Path):
    """(n, mean, spread) of the mean-based d_des over each trace in a cell."""
    vals = []
    for trace in sorted(cell.glob("trace_run*.csv")):
        try:
            vals.append(analyse(trace, trace.stem)["des_delta_mean"])
        except (ValueError, OSError) as exc:
            print(f"  skip {trace.name}: {exc}", file=sys.stderr)
    if not vals:
        return 0, float("nan"), float("nan"), []
    spread = max(vals) - min(vals) if len(vals) > 1 else 0.0
    return len(vals), st.mean(vals), spread, vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--cell", default="down_36Ns")
    args = ap.parse_args()

    print(f"{'run':<24}{'n':>3}{'d_des':>9}{'spread':>9}   values")
    print("-" * 62)
    for d in args.dirs:
        cell = d / "rl_X" / args.cell
        if not cell.is_dir():
            print(f"{d.name:<24}  (no {args.cell})")
            continue
        n, mean, spread, vals = cell_stats(cell)
        if not n:
            print(f"{d.name:<24}  (no usable traces)")
            continue
        print(f"{d.name:<24}{n:>3}{mean:>9.2f}{spread:>9.2f}   "
              f"{[round(v, 1) for v in vals]}")
    print("-" * 62)
    print(f"{'WBIC reference':<24}{'':>3}{201.1:>9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
