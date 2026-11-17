#!/usr/bin/env python3
"""
force_profile_probe.py — sample the vertical force response while training runs.

Model X's feedforward vertical command was measured constant to within 1.5 N
through a 180 N push: the policy never modulated it, and the whole correction
fell to WBIC's feedback terms, which took ~3x longer to ramp than the MPC's
feedforward. The Z model raises the training force bound so the policy has a
reason to learn that modulation.

This probe answers "is it learning it yet?" without waiting for the run to end.
Env 0 publishes to data/current/logs.csv (rewritten each episode), so each
sample is one recent episode. Per sample we record, over the disturbed window:

  fz_des_sd    spread of the total commanded vertical force. X sat at ~1.5 N.
               A policy that modulates has to move this first.
  corr         correlation between the applied disturbance and the commanded
               force. Pushing down should command MORE upward force, so a
               policy that reacts drives this NEGATIVE. Near zero means the
               command is ignoring the disturbance, which is X's failure.
  gain         N of commanded force per N of disturbance (OLS slope).

Usage:  force_profile_probe.py <run_dir> [--interval S] [--once]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

LOGS = Path("/home/tarik/ula/data/current/logs.csv")
TB = Path("/home/tarik/ula/data/tb_logs")

FZ_EXT = "MdlSimDriver_external_force_applied_world[2]"
FZ_DES = [f"MdlWBIC_wbc_Fr_des[{i}]" for i in (2, 5, 8, 11)]
FZ_ACT = [f"MdlWBIC_wbc_Fr[{i}]" for i in (2, 5, 8, 11)]
ONSET = "MdlSimDriver_external_force_onset_time"
TIME = "MdlSimDriver_sim_time"


def read_episode(seen=None):
    """Total vertical command/realised force vs applied disturbance, post-onset.

    The file is rewritten under us every episode, so a torn final row is normal;
    rows that do not parse are dropped rather than aborting the sample. `seen`
    is a set of (onset, sim_time) keys already collected, so repeated reads of
    one episode contribute each timestep once.
    """
    ext, des, act = [], [], []
    with LOGS.open(newline="") as fh:
        rdr = csv.DictReader(fh)
        if rdr.fieldnames is None or FZ_EXT not in rdr.fieldnames:
            return ext, des, act
        for row in rdr:
            try:
                t = float(row[TIME])
                onset = float(row[ONSET])
                if t < onset:
                    continue
                if seen is not None:
                    key = (round(onset, 4), round(t, 4))
                    if key in seen:
                        continue
                    seen.add(key)
                ext.append(float(row[FZ_EXT]))
                des.append(sum(float(row[c]) for c in FZ_DES))
                act.append(sum(float(row[c]) for c in FZ_ACT))
            except (TypeError, ValueError, KeyError):
                continue
    return ext, des, act


def stats(xs, ys):
    """(sd of ys, corr(xs, ys), OLS slope dy/dx). NaN when undefined."""
    n = len(xs)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sd = math.sqrt(syy / (n - 1))
    corr = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")
    slope = sxy / sxx if sxx > 0 else float("nan")
    return sd, corr, slope


def timesteps():
    """Latest total_timesteps from the newest tb_logs run, or -1."""
    runs = sorted((d for d in TB.iterdir() if d.is_dir()),
                  key=lambda d: d.stat().st_mtime, reverse=True)
    for run in runs[:1]:
        prog = run / "progress.csv"
        if not prog.exists():
            continue
        try:
            rows = list(csv.DictReader(prog.open()))
        except OSError:
            continue
        for row in reversed(rows):
            try:
                return int(float(row["time/total_timesteps"]))
            except (KeyError, TypeError, ValueError):
                continue
    return -1


def sample(out: Path, attempts: int = 25, gap: float = 4.0, need: int = 400):
    """Pool post-onset rows across repeated reads until `need` of them exist.

    logs.csv is rewritten at each env-0 reset and the force only starts 2-4 s
    into an episode, which often terminates early under 150 N, so any single
    read may hold no disturbed rows at all. Pooling across reads also spans
    several episodes, which widens the range of applied force the gain is fitted
    over.
    """
    seen: set = set()
    ext, des, act = [], [], []
    for attempt in range(attempts):
        e, d, a = read_episode(seen)
        ext += e
        des += d
        act += a
        if len(ext) >= need:
            break
        if attempt < attempts - 1:
            time.sleep(gap)
    if len(ext) < 100:
        return None
    des_sd, des_corr, des_gain = stats(ext, des)
    act_sd, act_corr, act_gain = stats(ext, act)
    rec = {
        "wall": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timesteps": timesteps(),
        "n": len(ext),
        "fz_ext_sd": round(stats(ext, ext)[0], 2),
        "fz_des_mean": round(sum(des) / len(des), 2),
        "fz_des_sd": round(des_sd, 2),
        "fz_des_corr": round(des_corr, 4),
        "fz_des_gain": round(des_gain, 4),
        "fz_act_mean": round(sum(act) / len(act), 2),
        "fz_act_sd": round(act_sd, 2),
        "fz_act_corr": round(act_corr, 4),
        "fz_act_gain": round(act_gain, 4),
    }
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec))
        if new:
            w.writeheader()
        w.writerow(rec)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    out = args.run_dir / "force_profile.csv"
    while True:
        try:
            rec = sample(out)
        except (OSError, csv.Error) as exc:
            rec, err = None, exc
            print(f"[probe] skipped: {err}", file=sys.stderr, flush=True)
        if rec:
            print(f"[probe] steps={rec['timesteps']:>9} "
                  f"Fz_des mean={rec['fz_des_mean']:7.1f} sd={rec['fz_des_sd']:6.2f} "
                  f"corr={rec['fz_des_corr']:+.3f} gain={rec['fz_des_gain']:+.3f}",
                  flush=True)
        if args.once:
            return 0 if rec else 1
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
