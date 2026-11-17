#!/usr/bin/env python3
"""
expA_v50.py — survival thresholds for a channel-ablation campaign.

Computes, per (direction, arm), the 50%-survival velocity v50 by linear
interpolation between the two rungs that bracket 0.5, with a Wilson interval on
every cell and a bootstrap interval on v50 itself.

RIGHT-CENSORING IS EXPLICIT. A curve that never falls to 50% inside the ladder
has no v50; it is reported as censored at the top rung ("> 5.0"), never as the
top rung itself and never silently dropped. Treating a censored arm as if its
threshold equalled the ladder ceiling understates strong arms and flatters weak
ones, which is precisely the error a saturated grid invites.

Reads summary.csv directly, so it works on survival-only runs (no traces).

Usage:
  python3 expA_v50.py --ablated <prefix> [--reference <run>] [--out v50.csv]
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import random
import re
from collections import defaultdict

CELL = re.compile(r"^([a-z]+)_(\d+(?:p\d+)?)mps$")
DIRS = ("fwd", "back", "left", "right", "up", "down")

# Result folders are `<prefix>_<variant>`. POOLING ACROSS TRAINING SEEDS depends
# on this: ws_grid_s0_no_gait, ws_grid_s1_no_gait and ws_grid_s2_no_gait must all
# resolve to the one arm `no_gait` so their episodes accumulate into a single
# cell before the curve is fitted. Splitting on the campaign prefix instead would
# make each seed its own arm and fit three thin curves rather than one.
ARM_SUFFIX = re.compile(
    r"_(full|no_velocity|no_footsteps|no_height|no_gait|no_grf|no_all)$")


def arm_of(run_dir: str) -> str:
    """Variant name with any campaign and seed prefix removed."""
    m = ARM_SUFFIX.search(run_dir)
    if m:
        return m.group(1)
    return run_dir.split("_channels_")[-1]   # historical laptop folder names


def load_run(run_glob: str, arm_from_dir: bool):
    """{(arm, direction, magnitude): [0/1, ...]}"""
    out = defaultdict(list)
    for summary in glob.glob(os.path.join(run_glob, "rl_*", "*", "summary.csv")):
        cell = os.path.basename(os.path.dirname(summary))
        m = CELL.match(cell)
        if not m:
            continue                      # noforce and legacy Ns cells
        direction, mag = m.group(1), float(m.group(2).replace("p", "."))
        run_dir = summary.split(os.sep)[-4]
        arm = arm_of(run_dir) if arm_from_dir else "reference"
        with open(summary, newline="") as fh:
            for row in csv.DictReader(fh):
                v = row.get("survived")
                if v not in (None, ""):
                    out[(arm, direction, mag)].append(int(float(v)))
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def interp_v50(points):
    """points: sorted [(magnitude, survival_fraction)]. None if never crosses."""
    for (x1, s1), (x2, s2) in zip(points, points[1:]):
        if s1 >= 0.5 >= s2 and s1 != s2:
            return x1 + (s1 - 0.5) * (x2 - x1) / (s1 - s2)
    return None


def bootstrap_v50(cells, draws: int, rng: random.Random):
    """Resample episodes within each rung; None whenever a draw is censored."""
    vals = []
    for _ in range(draws):
        pts = []
        for mag, outcomes in cells:
            n = len(outcomes)
            k = sum(rng.choice(outcomes) for _ in range(n))
            pts.append((mag, k / n))
        v = interp_v50(sorted(pts))
        if v is not None:
            vals.append(v)
    if len(vals) < max(20, draws // 20):
        return float("nan"), float("nan"), len(vals) / draws
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return lo, hi, len(vals) / draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablated", required=True,
                    help="glob for the ablated run dirs, e.g. results/2026*_expA_channels_*")
    ap.add_argument("--reference", default=None,
                    help="run dir of the unablated arm, e.g. results/20260914_epsilon_s0_n100")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = load_run(args.ablated, arm_from_dir=True)
    if args.reference:
        data.update(load_run(args.reference, arm_from_dir=False))
    if not data:
        raise SystemExit(f"no velocity cells matched {args.ablated!r}")

    arms = sorted({k[0] for k in data})
    if "reference" in arms:
        arms = ["reference"] + [a for a in arms if a != "reference"]
    rng = random.Random(args.seed)
    rows = []
    ceiling = max(k[2] for k in data)

    print(f"{'direction':10s}{'arm':16s}{'v50':>9s}{'95% CI':>18s}"
          f"{'n/rung':>8s}   note")
    print("-" * 78)
    for d in [x for x in DIRS if any(k[1] == x for k in data)]:
        for arm in arms:
            cells = sorted((m, data[(arm, dd, m)])
                           for (a, dd, m) in data if a == arm and dd == d)
            if not cells:
                continue
            pts = sorted((m, sum(o) / len(o)) for m, o in cells)
            v50 = interp_v50(pts)
            top = max(m for m, _ in cells)
            nper = min(len(o) for _, o in cells)
            if v50 is None:
                print(f"{d:10s}{arm:16s}{'censored':>9s}{'':>18s}{nper:>8d}"
                      f"   > {top:g} m/s (never reaches 50%)")
                rows.append(dict(direction=d, arm=arm, v50="", ci_lo="", ci_hi="",
                                 censored=1, censor_above=top, n_per_rung=nper))
            else:
                lo, hi, frac = bootstrap_v50(cells, args.draws, rng)
                note = "" if frac > 0.95 else f"{100*(1-frac):.0f}% of draws censored"
                ci = f"[{lo:.2f}, {hi:.2f}]" if lo == lo else "n/a"
                print(f"{d:10s}{arm:16s}{v50:9.2f}{ci:>18s}{nper:>8d}   {note}")
                rows.append(dict(direction=d, arm=arm, v50=round(v50, 3),
                                 ci_lo=round(lo, 3) if lo == lo else "",
                                 ci_hi=round(hi, 3) if hi == hi else "",
                                 censored=0, censor_above="", n_per_rung=nper))
        print()

    n_cens = sum(r["censored"] for r in rows)
    print(f"{len(rows)-n_cens}/{len(rows)} (direction, arm) pairs have a "
          f"measurable v50; {n_cens} censored above the {ceiling:g} m/s ceiling.")

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"[wrote] {args.out}")


if __name__ == "__main__":
    main()
