"""
Ground reaction force analysis:
  1. Time series of desired vs. realized vertical force for each leg.
  2. Per-leg vertical force distribution (box plot).
Source: ct_gait/0_wbc.csv
Output: forces_time_series.pdf/.png  and  forces_distribution.pdf/.png
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import apply_style, load_csv, col_float, save_fig
from config import WBC_CT_GAIT, POLICY_DT, LEGS, C

WINDOW_S   = 3.0   # seconds to show in time-series plot
LEG_COLORS = [C["fr"], C["fl"], C["hr"], C["hl"]]


def _load_forces(rows):
    """Return (Fr_des, Fr) arrays shaped (n_steps, 4, 3)."""
    n = len(rows)
    Fr_des = np.zeros((n, 4, 3))
    Fr     = np.zeros((n, 4, 3))
    axes_names = ["x", "y", "z"]
    for leg_i in range(4):
        for ax_i, ax_name in enumerate(axes_names):
            Fr_des[:, leg_i, ax_i] = col_float(rows, f"Fr_des_{leg_i}_{ax_name}")
            Fr[:, leg_i, ax_i]     = col_float(rows, f"Fr_{leg_i}_{ax_name}")
    return Fr_des, Fr


def run():
    apply_style()
    rows = load_csv(WBC_CT_GAIT)

    n_show = int(WINDOW_S / POLICY_DT)
    rows_w = rows[:n_show]
    t = np.arange(len(rows_w)) * POLICY_DT

    Fr_des_w, Fr_w = _load_forces(rows_w)
    Fr_des_all, Fr_all = _load_forces(rows)

    # ── 1. Time-series: vertical (z) force for each leg ──────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.5), sharex=True, sharey=True)

    for idx, (ax, leg) in enumerate(zip(axes.flat, LEGS)):
        fz_des = Fr_des_w[:, idx, 2]
        fz_real = Fr_w[:, idx, 2]
        ax.plot(t, fz_des,  color=C["desired"], linewidth=1.0, linestyle="--",
                label="Desired")
        ax.plot(t, fz_real, color=LEG_COLORS[idx], linewidth=1.4,
                label="Realized")
        ax.set_title(leg)
        ax.set_xlim(t[0], t[-1])
        if idx in (0, 2):
            ax.set_ylabel("$F_z$ (N)")
        if idx in (2, 3):
            ax.set_xlabel("Time (s)")

    # single legend for all subplots
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    save_fig(fig, "forces_time_series")

    # ── 2. Distribution: box plot of vertical forces per leg (stance steps) ──
    fig2, ax2 = plt.subplots(figsize=(5, 3.5))

    # Gather stance-phase Fz per leg using contact state
    contact = np.array([[float(r[f"gait_contact_{leg}"]) for leg in LEGS]
                        for r in rows])   # (n, 4)
    stance_fz = []
    for leg_i in range(4):
        mask = contact[:, leg_i] > 0.5
        stance_fz.append(Fr_all[:, leg_i, 2][mask])

    bplot = ax2.boxplot(stance_fz, labels=LEGS, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.5),
                        whiskerprops=dict(linewidth=1.0),
                        capprops=dict(linewidth=1.0),
                        flierprops=dict(marker=".", markersize=2, alpha=0.4))
    for patch, color in zip(bplot["boxes"], LEG_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax2.set_ylabel("Vertical GRF $F_z$ (N)  [stance phases]")
    ax2.set_xlabel("Leg")
    fig2.tight_layout()
    save_fig(fig2, "forces_distribution")


if __name__ == "__main__":
    run()
