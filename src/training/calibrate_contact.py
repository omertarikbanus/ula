#!/usr/bin/env python3
"""Calibrate the hysteresis contact detector from a rollout .npz file.

  calibrate_contact.py data/contact_calibration/rollout.npz \
      --out data/contact_calibration/report.txt

Rule: a leg turns on when F_z > on, turns off when F_z < off, starts off, and
resets to off at each episode start before the row's force is applied.
`replay_contact` implements this rule so the same function serves as the exact
replay check against the environment. The pair (on in 5..75 N, off in 0..on,
5 N steps) with the best F1 pooled over legs is chosen.
"""
import argparse
import os

import numpy as np


def episode_starts(data):
    """Return bool mask (T, E) marking the first row of each episode."""
    if "info_elapsed_step" in data.files:
        return np.asarray(data["info_elapsed_step"] == 0, dtype=np.bool_)
    term, trunc = data["term"], data["trunc"]
    starts = np.zeros((term.shape[0] + 1, term.shape[1]), dtype=np.bool_)
    starts[0] = True
    starts[2:] = term[:-1] | trunc[:-1]
    return starts


def replay_contact(leg_force_est, starts, on_n, off_n):
    """Replay the hysteresis rule on world-frame per-leg forces (T, E, 12)."""
    fz = np.asarray(leg_force_est[..., 2::3], dtype=np.float32)
    starts = np.asarray(starts, dtype=np.bool_)
    on_f = np.float32(on_n)
    off_f = np.float32(off_n)
    if off_f > on_f:
        raise ValueError(f"off_n ({off_n}) must not exceed on_n ({on_n})")
    out = np.empty(fz.shape, dtype=np.float32)
    state = np.zeros(fz.shape[1:], dtype=np.bool_)
    for t in range(fz.shape[0]):
        state = np.where(starts[t, :, None], False, state)
        state = np.where(fz[t] > on_f, True, np.where(fz[t] < off_f, False, state))
        out[t] = state
    return out


def precision_recall_f1(pred, truth):
    p, y = pred > 0.5, truth > 0.5
    tp = np.sum(p & y)
    prec = tp / max(np.sum(p), 1)
    rec = tp / max(np.sum(y), 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return float(prec), float(rec), float(f1)


def touchdown_delays(pred, truth, starts):
    """Policy steps from each true touchdown to the detector turning on.

    Only touchdowns with the detector off on the previous step count; the scan
    stops at the end of the stance phase or of the episode.
    """
    p, y = pred > 0.5, truth > 0.5
    steps, envs, legs = p.shape
    delays = []
    for e in range(envs):
        for leg in range(legs):
            for t in range(1, steps):
                if starts[t, e] or y[t - 1, e, leg] or not y[t, e, leg] or p[t - 1, e, leg]:
                    continue
                k = t
                while k < steps and y[k, e, leg] and (k == t or not starts[k, e]):
                    if p[k, e, leg]:
                        delays.append(k - t)
                        break
                    k += 1
    return delays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help="rollout .npz produced by src/training/rollout.py")
    ap.add_argument("--out", help="optional path to save the text report")
    args = ap.parse_args()

    data = np.load(args.npz)
    force, truth, starts = data["info_leg_force_est"], data["info_contact_true"], episode_starts(data)
    pairs = [(on, off) for on in range(5, 80, 5) for off in range(0, on + 1, 5)]
    scores = [precision_recall_f1(replay_contact(force, starts, on, off), truth) for on, off in pairs]
    best = max(range(len(pairs)), key=lambda i: scores[i][2])  # ties keep the first pair
    (on, off), (prec, rec, f1) = pairs[best], scores[best]
    delays = touchdown_delays(replay_contact(force, starts, on, off), truth, starts)
    median_delay = float(np.median(delays)) if delays else float("nan")
    report = (f"Rollout: {args.npz}\n"
              f"Chosen pair (best F1, all legs pooled): on={on} N, off={off} N\n"
              f"  precision={prec:.4f}  recall={rec:.4f}  F1={f1:.4f}\n"
              f"  touchdown delay (policy steps): median={median_delay:.1f} "
              f"({len(delays)} touchdowns)\n")
    print(report, end="")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(report)


if __name__ == "__main__":
    main()
