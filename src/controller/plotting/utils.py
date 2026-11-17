"""Shared helpers: CSV loading, smoothing, style application."""

import csv
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import STYLE, FIGURES_DIR


def apply_style():
    for k, v in STYLE.items():
        try:
            matplotlib.rcParams[k] = v
        except KeyError:
            pass


def load_csv(path):
    """Return list-of-dicts from a CSV file."""
    with open(path) as f:
        return list(csv.DictReader(f))


def col_float(rows, key):
    """Extract a column as a numpy float array."""
    return np.array([float(r[key]) for r in rows])


def smooth(x, window=20):
    """Simple uniform moving-average smoothing."""
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")


def split_episodes(rows, marker_col="reset_marker"):
    """
    Split rows into episodes at reset markers.
    Returns list of row-lists, one per episode (skipping the reset row itself).
    """
    episodes = []
    current = []
    for r in rows:
        if r.get(marker_col) == "1" and current:
            episodes.append(current)
            current = []
        current.append(r)
    if current:
        episodes.append(current)
    return episodes


def save_fig(fig, name, formats=("pdf", "png")):
    """Save a figure to the thesis figures directory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out = FIGURES_DIR / f"{name}.{fmt}"
        fig.savefig(out)
        print(f"  saved: {out}")
    plt.close(fig)


def quat_to_rpy(w, x, y, z):
    """Quaternion to roll-pitch-yaw (radians)."""
    roll  = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = math.asin(max(-1.0, min(1.0, 2*(w*y - z*x))))
    yaw   = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return roll, pitch, yaw


def recover_phase(sin_phi, cos_phi):
    """Recover normalized gait phase in [0, 1) from sin/cos encoding."""
    angle = np.arctan2(sin_phi, cos_phi)          # radians in [-π, π]
    return (angle / (2 * math.pi)) % 1.0
