"""
Foothold residual analysis:
  1. Time series of per-leg foothold residuals (x, y) during swing.
  2. Distribution (violin) of residual magnitudes per leg.
Source: ct_gait/0_log.csv  (action[15:23] = per-leg [x, y] foothold residuals)
Output: footholds_time_series.pdf/.png  and  footholds_distribution.pdf/.png
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import apply_style, load_csv, col_float, split_episodes, save_fig
from config import LOG_CT_GAIT, WBC_CT_GAIT, POLICY_DT, LEGS, C

# action indices: leg i → [15 + 2*i, 15 + 2*i + 1]
FOOTHOLD_START = 15
WINDOW_S = 4.0
LEG_COLORS = [C["fr"], C["fl"], C["hr"], C["hl"]]


def run():
    apply_style()
    rows_log = load_csv(LOG_CT_GAIT)
    rows_wbc = load_csv(WBC_CT_GAIT)

    episodes = split_episodes(rows_log)
    ep = episodes[0]

    n_show = min(int(WINDOW_S / POLICY_DT), len(ep))
    ep_w = ep[:n_show]
    t = np.arange(n_show) * POLICY_DT

    # align wbc to same episode (same length)
    n_wbc = min(n_show, len(rows_wbc))
    rows_wbc_w = rows_wbc[:n_wbc]
    t_wbc = np.arange(n_wbc) * POLICY_DT

    # ── 1. Time-series ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.5), sharex=True, sharey=True)

    for idx, (ax, leg) in enumerate(zip(axes.flat, LEGS)):
        rx = col_float(ep_w, f"action_{FOOTHOLD_START + 2*idx}")
        ry = col_float(ep_w, f"action_{FOOTHOLD_START + 2*idx + 1}")
        contact = col_float(rows_wbc_w[:n_show], f"gait_contact_{leg}")
        swing_mask = contact < 0.5

        ax.plot(t, rx, color=LEG_COLORS[idx], linewidth=1.2, label="$\\delta x$")
        ax.plot(t, ry, color=LEG_COLORS[idx], linewidth=1.2, linestyle="--",
                label="$\\delta y$")
        ax.fill_between(t, -1, 1, where=swing_mask, alpha=0.10,
                        color=LEG_COLORS[idx], label="swing")
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.set_title(leg)
        ax.set_ylim(-1.05, 1.05)
        if idx in (0, 2):
            ax.set_ylabel("Residual (normalized)")
        if idx in (2, 3):
            ax.set_xlabel("Time (s)")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    save_fig(fig, "footholds_time_series")

    # ── 2. Distribution over full episode ─────────────────────────────────────
    fig2, axes2 = plt.subplots(1, 2, figsize=(6, 3.5), sharey=True)

    n_ep = len(ep)
    n_wbc_ep = min(n_ep, len(rows_wbc))
    contact_all = np.array([[float(rows_wbc[j][f"gait_contact_{leg}"])
                              for leg in LEGS] for j in range(n_wbc_ep)])

    for dim, (ax, label) in enumerate(zip(axes2, ["$\\delta x$ residual", "$\\delta y$ residual"])):
        data_per_leg = []
        for leg_i in range(4):
            swing_mask = contact_all[:, leg_i] < 0.5
            vals = col_float(ep[:n_wbc_ep], f"action_{FOOTHOLD_START + 2*leg_i + dim}")
            data_per_leg.append(vals[swing_mask])

        parts = ax.violinplot(data_per_leg, positions=range(4),
                              showmedians=True, showextrema=True)
        for pc, color in zip(parts["bodies"], LEG_COLORS):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        ax.set_xticks(range(4))
        ax.set_xticklabels(LEGS)
        ax.set_xlabel("Leg")
        ax.set_title(label)
        ax.axhline(0, color="gray", linewidth=0.6)

    axes2[0].set_ylabel("Normalized residual [swing]")
    fig2.tight_layout()
    save_fig(fig2, "footholds_distribution")


if __name__ == "__main__":
    run()
