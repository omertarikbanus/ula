"""
Ablation plots:
  1. Effect of number of parallel environments (32 vs 128) on episode reward.
  2. Effect of n_steps on learning (two SB3 runs from n_steps_effect).
Source: num_env_effect/ (TensorBoard export format), n_steps_effect/ (SB3 progress)
Output: ablation_num_envs.pdf/.png  and  ablation_n_steps.pdf/.png
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import apply_style, load_csv, col_float, smooth, save_fig
from config import (NUM_ENV_32_REW, NUM_ENV_128_REW,
                    NUM_ENV_32_LEN, NUM_ENV_128_LEN,
                    N_STEPS_RUN1, N_STEPS_RUN2, C)

SMOOTH_WIN = 8


def _load_tb_export(path):
    """Load a TensorBoard CSV export (Wall time, Step, Value)."""
    rows = load_csv(path)
    steps  = np.array([float(r["Step"])  for r in rows])
    values = np.array([float(r["Value"]) for r in rows])
    return steps, values


def run():
    apply_style()

    # ── 1. Num-envs effect ────────────────────────────────────────────────────
    steps_32,  rew_32  = _load_tb_export(NUM_ENV_32_REW)
    steps_128, rew_128 = _load_tb_export(NUM_ENV_128_REW)

    fig, ax = plt.subplots()
    ax.plot(steps_32  / 1e6, smooth(rew_32,  SMOOTH_WIN),
            color=C["actual"], linewidth=1.5, label="32 envs")
    ax.plot(steps_128 / 1e6, smooth(rew_128, SMOOTH_WIN),
            color=C["desired"], linewidth=1.5, linestyle="--", label="128 envs")
    ax.set_xlabel("Environment steps ($\\times 10^6$)")
    ax.set_ylabel("Mean episode return")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, "ablation_num_envs")

    # ── 2. n_steps effect ─────────────────────────────────────────────────────
    rows1 = load_csv(N_STEPS_RUN1)
    rows2 = load_csv(N_STEPS_RUN2)

    def _progress(rows):
        steps  = col_float(rows, "time/total_timesteps") / 1e6
        reward = col_float(rows, "rollout/ep_rew_mean")
        return steps, reward

    s1, r1 = _progress(rows1)
    s2, r2 = _progress(rows2)

    fig2, ax2 = plt.subplots()
    ax2.plot(s1, smooth(r1, SMOOTH_WIN), color=C["actual"],  linewidth=1.5, label="run 1")
    ax2.plot(s2, smooth(r2, SMOOTH_WIN), color=C["desired"], linewidth=1.5,
             linestyle="--", label="run 2")
    ax2.set_xlabel("Environment steps ($\\times 10^6$)")
    ax2.set_ylabel("Mean episode return")
    ax2.legend(frameon=False)
    fig2.tight_layout()
    save_fig(fig2, "ablation_n_steps")


if __name__ == "__main__":
    run()
