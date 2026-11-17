"""
Training curves: episode reward mean and episode length mean vs. timesteps.
Source: tb_logs/20260222_125504/progress.csv  (SB3 progress format)
Output: training_curves.pdf / .png
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import apply_style, load_csv, col_float, smooth, save_fig
from config import TRAINING_MAIN, C

SMOOTH_WIN = 30   # rows


def run():
    apply_style()
    rows = load_csv(TRAINING_MAIN)

    steps  = col_float(rows, "time/total_timesteps") / 1e6   # → millions
    reward = col_float(rows, "rollout/ep_rew_mean")
    ep_len = col_float(rows, "rollout/ep_len_mean")

    reward_s = smooth(reward, SMOOTH_WIN)
    ep_len_s = smooth(ep_len, SMOOTH_WIN)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.5, 4.5), sharex=True)

    # — Reward panel —
    ax1.plot(steps, reward,   color=C["fill"],    linewidth=0.8, alpha=0.6, label="raw")
    ax1.plot(steps, reward_s, color=C["actual"],  linewidth=1.8, label="smoothed")
    ax1.set_ylabel("Mean episode return")
    ax1.legend(frameon=False)

    # — Episode length panel —
    ax2.plot(steps, ep_len,   color=C["fill"],    linewidth=0.8, alpha=0.6)
    ax2.plot(steps, ep_len_s, color=C["actual"],  linewidth=1.8)
    ax2.set_ylabel("Mean episode length (steps)")
    ax2.set_xlabel("Environment steps ($\\times 10^6$)")
    ax2.axhline(1000, color="gray", linewidth=0.8, linestyle="--", label="max horizon")
    ax2.legend(frameon=False)

    fig.tight_layout()
    save_fig(fig, "training_curves")


if __name__ == "__main__":
    run()
