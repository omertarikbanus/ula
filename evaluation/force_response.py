#!/usr/bin/env python3
"""
force_response.py — how fast a controller develops vertical force under a push.

The vertical failure is not a missing correction but a late one. Under a 180 N
down-push, WBIC and RL both end up commanding ~315 N through the WBIC QP; WBIC
gets there in ~40 ms while RL takes ~120-140 ms, and the height lost during that
delay is what breaches the floor. So the quantity worth measuring is the ramp
latency, not the peak.

Two channels matter and they say different things:

  Fr_des  feedforward. Under WBIC the MPC replans and drives this up within a
          couple of cycles. Under RL the policy owns it, and an untrained policy
          emits action 0 -> mapRange_(0,-1,1,0,250) = 125 N/leg -> 250 N total,
          constant, carrying no information about the disturbance. A policy that
          has learned vertical rejection has to move THIS.
  Fr      what the QP actually applied. Reaches the same peak either way; the
          feedback terms get there eventually because they act on accumulated
          tracking error. Its latency is the symptom.

Usage:
  force_response.py <trace.csv> [<trace.csv> ...] [--label-from-parent]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

TIME = "MdlSimDriver_sim_time"
ONSET = "MdlSimDriver_external_force_onset_time"
FZ_EXT = "MdlSimDriver_external_force_applied_world[2]"
FZ_DES = [f"MdlWBIC_wbc_Fr_des[{i}]" for i in (2, 5, 8, 11)]
FZ_ACT = [f"MdlWBIC_wbc_Fr[{i}]" for i in (2, 5, 8, 11)]
# Same estimated base height the survival criterion scores (core.metrics.COL_Z).
Z_CANDIDATES = ("MdlStateEstimator_p[2]",)


def load(path: Path):
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh)]
    if not rows:
        raise ValueError(f"{path}: empty trace")
    zcol = next((c for c in Z_CANDIDATES if c in rows[0]), None)
    out = []
    for r in rows:
        try:
            rec = {
                "t": float(r[TIME]),
                "onset": float(r[ONSET]),
                "fz_ext": float(r[FZ_EXT]),
                "des": sum(float(r[c]) for c in FZ_DES),
                "act": sum(float(r[c]) for c in FZ_ACT),
                "z": float(r[zcol]) if zcol else float("nan"),
            }
        except (TypeError, ValueError, KeyError):
            continue
        out.append(rec)
    return out


def sd(xs):
    n = len(xs)
    if n < 2:
        return float("nan")
    m = sum(xs) / n
    return (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


def ramp_ms(rows, onset, series, baseline, peak, frac=0.9):
    """ms from onset until `series` first reaches `frac` of its rise to `peak`.

    Measured against each trace's own baseline and peak so a policy that idles
    at a different force is still compared on how quickly it covers its own
    range, not on absolute newtons.
    """
    target = baseline + frac * (peak - baseline)
    if peak <= baseline:
        return float("nan")
    for r in rows:
        if r["t"] >= onset and r[series] >= target:
            return (r["t"] - onset) * 1000.0
    return float("nan")


def analyse(path: Path, label: str):
    rows = load(path)
    onset = rows[0]["onset"]
    pre = [r for r in rows if r["t"] < onset]
    # The pulse is 0.2 s; allow 0.4 s to catch a ramp that outlasts it.
    post = [r for r in rows if onset <= r["t"] <= onset + 0.4]
    if len(pre) < 20 or len(post) < 20:
        raise ValueError(f"{path}: too few samples (pre={len(pre)} post={len(post)})")

    des_base = sum(r["des"] for r in pre) / len(pre)
    act_base = sum(r["act"] for r in pre) / len(pre)
    des_peak = max(r["des"] for r in post)
    act_peak = max(r["act"] for r in post)
    zs = [r["z"] for r in post if r["z"] == r["z"]]

    # Mean response over the pulse itself. A max over the window is one sample
    # out of ~100, high-variance and biased upward -- measured across three
    # traces of one checkpoint it spread 2.0 N against a ~1 N effect, which is
    # not an estimator that can show a learning curve. The pulse is a square
    # wave, so averaging over it keeps the same quantity and divides the noise
    # by sqrt(n) instead of amplifying it.
    pulse = [r for r in rows if onset <= r["t"] <= onset + 0.2]
    des_mean = (sum(r["des"] for r in pulse) / len(pulse)) if pulse else float("nan")
    act_mean = (sum(r["act"] for r in pulse) / len(pulse)) if pulse else float("nan")

    return {
        "label": label,
        "fz_ext_peak": min(r["fz_ext"] for r in post),
        "des_base": des_base,
        "des_base_sd": sd([r["des"] for r in pre]),
        "des_peak": des_peak,
        "des_delta": des_peak - des_base,
        # Preferred over des_delta for tracking learning: same quantity, far
        # lower variance.
        "des_delta_mean": des_mean - des_base,
        "act_delta_mean": act_mean - act_base,
        "des_ramp_ms": ramp_ms(rows, onset, "des", des_base, des_peak),
        "act_base": act_base,
        "act_peak": act_peak,
        "act_delta": act_peak - act_base,
        "act_ramp_ms": ramp_ms(rows, onset, "act", act_base, act_peak),
        "z_min": min(zs) if zs else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traces", nargs="+", type=Path)
    ap.add_argument("--label-from-parent", action="store_true",
                    help="label each row by its grandparent dir (the cell name)")
    args = ap.parse_args()

    results = []
    for p in args.traces:
        label = p.parent.parent.name if args.label_from_parent else p.parent.name
        try:
            results.append(analyse(p, label))
        except (ValueError, OSError) as exc:
            print(f"skip {p}: {exc}", file=sys.stderr)

    if not results:
        return 1

    hdr = (f"{'trace':<22}{'Fz_ext':>8}{'des_base':>10}{'(sd)':>7}"
           f"{'des_pk':>8}{'d_des':>7}{'des_ms':>8}"
           f"{'act_base':>10}{'act_pk':>8}{'d_act':>7}{'act_ms':>8}{'z_min':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['label'][:22]:<22}{r['fz_ext_peak']:>8.0f}"
              f"{r['des_base']:>10.1f}{r['des_base_sd']:>7.2f}"
              f"{r['des_peak']:>8.1f}{r['des_delta']:>7.1f}{r['des_ramp_ms']:>8.0f}"
              f"{r['act_base']:>10.1f}{r['act_peak']:>8.1f}{r['act_delta']:>7.1f}"
              f"{r['act_ramp_ms']:>8.0f}{r['z_min']:>7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
