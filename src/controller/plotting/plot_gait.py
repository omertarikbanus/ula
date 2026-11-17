"""
Gait analysis: contact-state raster and gait phase evolution.
Source: ct_gait/0_wbc.csv  (clean run, per-step WBC logging)
Output: gait_analysis.pdf / .png
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from utils import apply_style, load_csv, col_float, save_fig
from config import WBC_CT_GAIT, POLICY_DT, LEGS, C

# Show only this many seconds from the start of the first episode
WINDOW_S = 4.0
LEG_COLORS = [C["fr"], C["fl"], C["hr"], C["hl"]]


def run():
    apply_style()
    rows = load_csv(WBC_CT_GAIT)

    n_show = int(WINDOW_S / POLICY_DT)
    rows = rows[:n_show]
    t = np.arange(len(rows)) * POLICY_DT

    contacts = np.array([[float(r[f"gait_contact_{leg}"]) for leg in LEGS] for r in rows])
    phase    = col_float(rows, "gait_phase")
    delta    = col_float(rows, "gait_delta_theta")

    fig, axes = plt.subplots(3, 1, figsize=(5.5, 5.5),
                             gridspec_kw={"height_ratios": [2.5, 1, 1]})

    # — Contact raster —
    ax_raster = axes[0]
    for i, leg in enumerate(LEGS):
        c = contacts[:, i]
        # shade stance (contact=1) intervals
        in_stance = False
        t_start = 0.0
        for j in range(len(c)):
            if c[j] > 0.5 and not in_stance:
                t_start = t[j]
                in_stance = True
            elif c[j] <= 0.5 and in_stance:
                ax_raster.barh(i, t[j] - t_start, left=t_start,
                               height=0.6, color=LEG_COLORS[i], alpha=0.85)
                in_stance = False
        if in_stance:
            ax_raster.barh(i, t[-1] - t_start, left=t_start,
                           height=0.6, color=LEG_COLORS[i], alpha=0.85)

    ax_raster.set_yticks(range(len(LEGS)))
    ax_raster.set_yticklabels(LEGS)
    ax_raster.set_xlim(t[0], t[-1])
    ax_raster.set_xlabel("")
    ax_raster.set_ylabel("Leg")
    ax_raster.set_title("Contact state (stance = filled)")

    patches = [mpatches.Patch(color=LEG_COLORS[i], label=LEGS[i]) for i in range(len(LEGS))]
    ax_raster.legend(handles=patches, frameon=False, loc="upper right",
                     ncol=len(LEGS), fontsize=8)

    # — Gait phase —
    ax_phase = axes[1]
    ax_phase.plot(t, phase, color=C["actual"], linewidth=1.2)
    ax_phase.set_ylabel("$\\phi$ (rad)")
    ax_phase.set_xlim(t[0], t[-1])

    # — Phase increment (learned control) —
    ax_delta = axes[2]
    ax_delta.plot(t, delta, color=C["cmd"], linewidth=1.0)
    ax_delta.set_ylabel("$\\Delta\\phi$")
    ax_delta.set_xlabel("Time (s)")
    ax_delta.set_xlim(t[0], t[-1])

    for ax in axes[:-1]:
        ax.set_xticklabels([])

    fig.tight_layout()
    save_fig(fig, "gait_analysis")


if __name__ == "__main__":
    run()
