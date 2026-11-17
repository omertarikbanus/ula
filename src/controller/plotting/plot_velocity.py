"""
Forward velocity tracking: commanded vs. realized velocity over one episode.
Source: ct_gait/0_log.csv  (clean run, no disturbance, cmd = 3 m/s)
Output: velocity_tracking.pdf / .png
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import apply_style, load_csv, col_float, split_episodes, smooth, save_fig
from config import LOG_CT_GAIT, POLICY_DT, C

SMOOTH_WIN  = 15    # steps (~0.15 s) — removes gait-frequency ripple
SS_START_S  = 2.0   # seconds after which motion is considered steady-state
SS_END_S    = 8.5   # exclude terminal drop


def run():
    apply_style()
    rows = load_csv(LOG_CT_GAIT)

    episodes = split_episodes(rows)
    ep = episodes[0]

    t      = np.arange(len(ep)) * POLICY_DT
    vx     = col_float(ep, "x_velocity")
    vx_sm  = smooth(vx, SMOOTH_WIN)
    cmd    = col_float(ep, "cmd_vel_x")

    # Steady-state mean (raw signal, window excludes transient and terminal drop)
    ss_mask  = (t >= SS_START_S) & (t <= SS_END_S)
    vx_ss    = float(np.mean(vx[ss_mask]))

    fig, ax = plt.subplots()

    ax.plot(t, cmd,   color=C["cmd"],    linewidth=1.2, linestyle="--", label="Commanded $v_x$")
    ax.plot(t, vx,    color=C["actual"], linewidth=0.8, alpha=0.35, label="Realized $v_x$")
    ax.plot(t, vx_sm, color=C["actual"], linewidth=1.8, label="Realized $v_x$ (smoothed)")

    # Steady-state mean line
    ax.axhline(vx_ss, color="gray", linewidth=1.0, linestyle=":",
               label=f"Steady-state mean")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Forward velocity (m/s)")
    ax.legend(frameon=False)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0, top=3.05)

    # Add mean value as an extra tick on the y-axis
    existing_ticks = [v for v in ax.get_yticks() if 0 <= v <= 3.05]
    existing_ticks.append(vx_ss)
    ax.set_yticks(sorted(existing_ticks))
    ax.set_yticklabels([
        f"{v:.2f}" if abs(v - vx_ss) < 1e-9 else f"{v:g}"
        for v in sorted(existing_ticks)
    ])
    # Shrink the mean tick label
    for label, tick in zip(ax.get_yticklabels(), sorted(existing_ticks)):
        if abs(tick - vx_ss) < 1e-9:
            label.set_fontsize(label.get_fontsize() - 1.5)

    fig.tight_layout()
    save_fig(fig, "velocity_tracking")


if __name__ == "__main__":
    run()
