"""
Realized vs. filtered ground reaction forces.

Shows the raw realized contact force (Fr) alongside a low-pass filtered
version for each leg's vertical (z) component. Also overlays the RL
desired force (Fr_des) to show the full tracking chain:
  RL desired → WBIC QP → realized (raw) → realized (filtered)

Two panels per leg:
  Left : vertical force Fz  (desired, realized raw, realized filtered)
  Right: horizontal Fx      (realized raw vs filtered)

Source: ct_gait/0_wbc.csv  (clean run for steady analysis)
        disturb_50N/0_wbc.csv  (disturbance run)
Output: forces_realized_vs_filtered_clean.pdf/.png
        forces_realized_vs_filtered_disturb.pdf/.png
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from utils import apply_style, load_csv, col_float, save_fig
from config import WBC_CT_GAIT, WBC_DISTURB, POLICY_DT, LEGS, C

WINDOW_S   = 3.0   # seconds to display
BUTTER_FC  = 5.0   # Hz — low-pass cutoff
BUTTER_ORD = 4
LEG_COLORS = [C["fr"], C["fl"], C["hr"], C["hl"]]


def _butter_lowpass(data, fs, fc=BUTTER_FC, order=BUTTER_ORD):
    nyq = 0.5 * fs
    normal_cutoff = fc / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, data)


def _make_figure(wbc_path, label):
    rows = load_csv(wbc_path)
    n_show = int(WINDOW_S / POLICY_DT)
    rows = rows[:n_show]
    t = np.arange(len(rows)) * POLICY_DT
    fs = 1.0 / POLICY_DT   # Hz

    fig, axes = plt.subplots(2, 4, figsize=(10, 4.5),
                             sharex=True)

    for leg_i, leg in enumerate(LEGS):
        # --- Vertical Fz ---
        fz_des  = col_float(rows, f"Fr_des_{leg_i}_z")
        fz_real = col_float(rows, f"Fr_{leg_i}_z")
        fz_filt = _butter_lowpass(fz_real, fs)

        ax = axes[0, leg_i]
        ax.plot(t, fz_des,  color="gray",             linewidth=0.9,
                linestyle=":", label="Desired")
        ax.plot(t, fz_real, color=LEG_COLORS[leg_i],  linewidth=0.8,
                alpha=0.5, label="Realized (raw)")
        ax.plot(t, fz_filt, color=LEG_COLORS[leg_i],  linewidth=1.6,
                label="Realized (filtered)")
        ax.set_title(leg)
        ax.set_xlim(t[0], t[-1])
        if leg_i == 0:
            ax.set_ylabel("$F_z$ (N)")

        # --- Horizontal Fx ---
        fx_real = col_float(rows, f"Fr_{leg_i}_x")
        fx_filt = _butter_lowpass(fx_real, fs)
        fx_des  = col_float(rows, f"Fr_des_{leg_i}_x")

        ax2 = axes[1, leg_i]
        ax2.plot(t, fx_des,  color="gray",             linewidth=0.9,
                 linestyle=":")
        ax2.plot(t, fx_real, color=LEG_COLORS[leg_i],  linewidth=0.8,
                 alpha=0.5)
        ax2.plot(t, fx_filt, color=LEG_COLORS[leg_i],  linewidth=1.6)
        ax2.set_xlabel("Time (s)")
        ax2.set_xlim(t[0], t[-1])
        if leg_i == 0:
            ax2.set_ylabel("$F_x$ (N)")

    # Single shared legend at the top
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False,
               fontsize=9, ncol=3)
    fig.suptitle(f"Realized vs. filtered GRF — {label}", y=1.01)
    fig.tight_layout()
    return fig


def run():
    apply_style()

    fig_clean = _make_figure(WBC_CT_GAIT, "clean locomotion")
    save_fig(fig_clean, "forces_realized_vs_filtered_clean")

    fig_dist = _make_figure(WBC_DISTURB, "disturbance run")
    save_fig(fig_dist, "forces_realized_vs_filtered_disturb")


if __name__ == "__main__":
    run()
