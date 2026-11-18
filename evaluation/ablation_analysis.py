#!/usr/bin/env python3
"""
ablation_analysis.py — Join per-variant journal metrics into one comparison.

A channel-ablation campaign writes one results folder per variant
(`<prefix>_full`, `<prefix>_no_velocity`, ...). `run.py analyse` produces
`journal_metrics_long.csv` for each of those independently. This joins them and
reports, per metric, each variant's mean with its bootstrap interval and the
delta against the unablated reference.

The reference may be absent (--skip-reference campaigns); the delta columns are
then omitted rather than silently computed against an arbitrary arm.

Usage:
    python3 ablation_analysis.py --prefix 20260915-000548_expB_nominal_0p7
    python3 ablation_analysis.py --prefix <p> --metrics mechanical_cot_abs,torque_rms_Nm
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
if __package__:
    from .core import results as R
else:
    from core import results as R

ANALYSIS_DIR = R.ANALYSIS_DIR
RESULTS_DIR = R.RESULTS_DIR

# The nominal-cost metrics that carry the "without sacrificing nominal
# performance" claim, plus the effort measures the paper reports alongside CoT.
DEFAULT_METRICS = [
    "mechanical_cot_abs", "mechanical_cot_positive",
    "mech_power_abs_mean_W", "mech_energy_abs_J",
    "torque_rms_Nm", "torque_p95_abs_Nm", "torque_peak_abs_Nm",
    "torque_rate_rms_Nm_s", "torque_saturation_fraction",
    "horizontal_displacement_m", "mean_vx", "vx_rmse", "mean_z",
]

REFERENCE_TAG = "full"


def _variant_of(folder: str, prefix: str) -> str:
    return folder[len(prefix) + 1:] if folder.startswith(prefix + "_") else folder


def load_long(run: str) -> dict:
    """{(metric, controller): row} from one run's journal_metrics_long.csv."""
    path = ANALYSIS_DIR / run / "journal_metrics_long.csv"
    if not path.is_file():
        return {}
    out = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            key = (row.get("metric"), row.get("controller") or row.get("tag"))
            out[key] = row
    return out


def _f(row, key):
    try:
        v = float(row.get(key, ""))
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True,
                    help="campaign prefix, e.g. 20260915-000548_expB_nominal_0p7")
    ap.add_argument("--metrics", default=None,
                    help="comma list; default is the nominal-cost set")
    ap.add_argument("--out", default=None, help="write the table as CSV here")
    args = ap.parse_args()

    metrics = ([m.strip() for m in args.metrics.split(",") if m.strip()]
               if args.metrics else DEFAULT_METRICS)

    runs = sorted(d.name for d in RESULTS_DIR.iterdir()
                  if d.is_dir() and d.name.startswith(args.prefix + "_"))
    if not runs:
        raise SystemExit(f"no result folders matching {args.prefix}_*")

    data = {}
    for run in runs:
        variant = _variant_of(run, args.prefix)
        loaded = load_long(run)
        if not loaded:
            print(f"[warn] no journal_metrics_long.csv for {run} "
                  f"-- run: python3 run.py analyse --run {run}")
        data[variant] = loaded

    variants = list(data)
    have_ref = REFERENCE_TAG in variants
    ordered = ([REFERENCE_TAG] if have_ref else []) + \
              [v for v in variants if v != REFERENCE_TAG]

    controllers = sorted({c for d in data.values() for (_, c) in d})
    rows = []
    for controller in controllers:
        print(f"\n=== {controller} " + "=" * 56)
        head = f"{'metric':30s}" + "".join(f"{v:>22s}" for v in ordered)
        print(head)
        print("-" * len(head))
        for metric in metrics:
            ref = data.get(REFERENCE_TAG, {}).get((metric, controller))
            ref_mean = _f(ref, "mean") if ref else None
            cells = []
            for v in ordered:
                row = data[v].get((metric, controller))
                mean = _f(row, "mean") if row else None
                if mean is None:
                    cells.append(f"{'--':>22s}")
                    rows.append({"controller": controller, "metric": metric,
                                 "variant": v, "mean": "", "delta": "",
                                 "pct": ""})
                    continue
                lo, hi = (_f(row, "ci_lo"), _f(row, "ci_hi"))
                txt = f"{mean:.4g}"
                delta = pct = ""
                if have_ref and v != REFERENCE_TAG and ref_mean not in (None, 0):
                    d = mean - ref_mean
                    delta, pct = f"{d:.4g}", f"{100.0 * d / ref_mean:.1f}"
                    txt += f" ({pct:>5s}%)"
                cells.append(f"{txt:>22s}")
                rows.append({"controller": controller, "metric": metric,
                             "variant": v, "mean": f"{mean:.6g}",
                             "ci_lo": "" if lo is None else f"{lo:.6g}",
                             "ci_hi": "" if hi is None else f"{hi:.6g}",
                             "delta": delta, "pct": pct})
            print(f"{metric:30s}" + "".join(cells))
        if not have_ref:
            print(f"\n[note] no '{REFERENCE_TAG}' arm in this campaign; deltas "
                  f"omitted. Join an external reference before interpreting.")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["controller", "metric", "variant", "mean", "ci_lo", "ci_hi",
                "delta", "pct"]
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\n[wrote] {out}")


if __name__ == "__main__":
    main()
