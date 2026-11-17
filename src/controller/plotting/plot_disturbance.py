"""
Disturbance behavior: forward velocity and applied lateral force over one episode.
Source: disturb_50N/0_log.csv  (periodic lateral pushes, cmd = 1 m/s)
Output: disturbance_recovery.pdf / .png
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import apply_style, load_csv, col_float, split_episodes, save_fig
from config import LOG_DISTURB, POLICY_DT, C


def run():
    apply_style()
    rows = load_csv(LOG_DISTURB)

    episodes = split_episodes(rows)
    # Pick the episode with the richest disturbance events (most large-force steps)
    def max_abs_fx(ep):
        fxs = [abs(float(r["applied_fx"])) for r in ep]
        return max(fxs) if fxs else 0.0
    ep = max(episodes, key=max_abs_fx)

    t    = np.arange(len(ep)) * POLICY_DT
    vx   = col_float(ep, "x_velocity")
    cmd  = col_float(ep, "cmd_vel_x")
    fx   = col_float(ep, "applied_fx")
    fy   = col_float(ep, "applied_fy")
    fmag = np.sqrt(fx**2 + fy**2)
    z    = col_float(ep, "body_z")

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(5.5, 5.5), sharex=True)

    # — Forward velocity —
    ax1.plot(t, cmd, color=C["cmd"],    linewidth=1.0, linestyle="--", label="Commanded $v_x$")
    ax1.plot(t, vx,  color=C["actual"], linewidth=1.4, label="Realized $v_x$")
    ax1.fill_between(t, cmd, vx, alpha=0.12, color=C["actual"])
    ax1.set_ylabel("$v_x$ (m/s)")
    ax1.legend(frameon=False, loc="upper right")

    # — Body height —
    ax2.plot(t, z, color=C["alt"], linewidth=1.2)
    ax2.axhline(0.30, color="gray", linewidth=0.7, linestyle="--", label="nominal $z$")
    ax2.set_ylabel("Body height $z$ (m)")
    ax2.legend(frameon=False)

    # — Disturbance force magnitude —
    ax3.fill_between(t, 0, fmag, color=C["desired"], alpha=0.6, label="|$F_{ext}$|")
    ax3.set_ylabel("$|F_{ext}|$ (N)")
    ax3.set_xlabel("Time (s)")
    ax3.legend(frameon=False)
    ax3.set_xlim(t[0], t[-1])

    for ax in (ax1, ax2):
        ax.set_xlim(t[0], t[-1])

    fig.tight_layout()
    save_fig(fig, "disturbance_recovery")


if __name__ == "__main__":
    run()
