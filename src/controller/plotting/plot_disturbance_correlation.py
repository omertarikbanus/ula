"""
Disturbance correlation analysis.

Three panels:
  1. f_ext_x vs. net horizontal GRF_x  (time series + scatter)
     → friction forces oppose the push (GRF_x ≈ -f_ext_x)
  2. f_ext_x vs. Center of Pressure x  (CoP = Σ Fz_i·foot_x_i / Σ Fz_i)
     → CoP shifts in the direction of the push for balance
  3. |f_ext| vs. foothold residual magnitude per leg
     → learned footholds shift under disturbance
  4. |f_ext| vs. forward speed
     → gait speed degrades under larger pushes

Source: disturb_50N/0_log.csv + disturb_50N/0_wbc.csv
Output: disturbance_grf_correlation.pdf/.png
         disturbance_foothold_correlation.pdf/.png
         disturbance_speed_correlation.pdf/.png
"""

import numpy as np
import matplotlib.pyplot as plt
from utils import apply_style, load_csv, col_float, save_fig
from config import LOG_DISTURB, WBC_DISTURB, POLICY_DT, LEGS, C

# Leg index → WBC leg number (FR=0, FL=1, HR=2, HL=3)
N_LEGS = 4
# Action foothold residual start index (per log CSV columns action_15..action_22)
FOOTHOLD_START = 15

# ── Alignment helpers ─────────────────────────────────────────────────────────

def _load_episodes(log_path, wbc_path, n_episodes=6, ep_len=1000):
    """
    Load log and wbc episode-by-episode.

    The wbc CSV has 2 extra initialisation rows per episode.
    Returns two lists of length n_episodes: log_eps, wbc_eps,
    each a list of row dicts.
    """
    rows_log = load_csv(log_path)
    rows_wbc = load_csv(wbc_path)

    log_eps, wbc_eps = [], []

    # Locate episode boundaries in wbc by scanning reset regions
    # (all-zero contact marks an inter-episode gap)
    wbc_starts = _find_wbc_episode_starts(rows_wbc, n_episodes, ep_len)

    for ep in range(n_episodes):
        l0 = ep * ep_len
        l1 = l0 + ep_len
        log_eps.append(rows_log[l0:l1])

        w0 = wbc_starts[ep]
        w1 = w0 + ep_len
        wbc_eps.append(rows_wbc[w0:w1])

    return log_eps, wbc_eps


def _find_wbc_episode_starts(rows, n_episodes, ep_len):
    """
    Find the row index in wbc where each episode's data begins.
    Skips the small reset gap (zero-contact rows) at the start of each episode.
    """
    starts = []
    search_from = 0
    for ep in range(n_episodes):
        # Skip any zero-Fr rows from the previous reset
        i = search_from
        while i < len(rows) and abs(float(rows[i]["Fr_0_z"])) < 0.5:
            i += 1
        starts.append(i)
        search_from = i + ep_len
    return starts


# ── Signal extraction ─────────────────────────────────────────────────────────

def _net_grfx(wbc_rows):
    """Net horizontal GRF in X: sum over all four legs."""
    total = np.zeros(len(wbc_rows))
    for leg in range(N_LEGS):
        total += col_float(wbc_rows, f"Fr_{leg}_x")
    return total


def _cop_x(wbc_rows):
    """
    Center of Pressure X-coordinate.
    CoP_x = Σ(Fz_i · foot_x_i) / Σ(Fz_i)  using world-frame foot positions.
    Only stance legs (Fz > threshold) contribute.
    """
    Fz_threshold = 5.0   # N — ignore near-zero contact forces
    n = len(wbc_rows)
    cop = np.full(n, np.nan)
    for k, r in enumerate(wbc_rows):
        num, den = 0.0, 0.0
        for leg in range(N_LEGS):
            fz = float(r[f"Fr_{leg}_z"])
            if fz > Fz_threshold:
                fx_pos = float(r[f"foot_pos_sim_{leg}_x"])
                num += fz * fx_pos
                den += fz
        if den > 0:
            cop[k] = num / den
    return cop


def _foothold_residual_mag(log_rows, leg_i):
    """L2 magnitude of foothold residual for leg i (action space, normalized)."""
    dx = col_float(log_rows, f"action_{FOOTHOLD_START + 2*leg_i}")
    dy = col_float(log_rows, f"action_{FOOTHOLD_START + 2*leg_i + 1}")
    return np.sqrt(dx**2 + dy**2)


# ── Plot 1: GRF correlation ───────────────────────────────────────────────────

def plot_grf_correlation(log_eps, wbc_eps):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))

    all_fext_x, all_net_grfx, all_cop_x = [], [], []

    for ep_i in range(len(log_eps)):
        fx    = col_float(log_eps[ep_i], "applied_fx")
        net   = _net_grfx(wbc_eps[ep_i])
        cop   = _cop_x(wbc_eps[ep_i])
        # Remove NaN CoP rows
        valid = ~np.isnan(cop)
        all_fext_x.append(fx)
        all_net_grfx.append(net)
        all_cop_x.append((fx[valid], cop[valid]))

    fext_x  = np.concatenate(all_fext_x)
    net_grfx = np.concatenate(all_net_grfx)

    # — Left: scatter f_ext_x vs net GRF_x —
    ax = axes[0]
    ax.scatter(fext_x, net_grfx, s=2, alpha=0.25, color=C["actual"], linewidths=0)
    # Fit line
    mask = np.isfinite(fext_x) & np.isfinite(net_grfx)
    m, b = np.polyfit(fext_x[mask], net_grfx[mask], 1)
    xl = np.array([fext_x.min(), fext_x.max()])
    ax.plot(xl, m*xl + b, color=C["desired"], linewidth=1.5,
            label=f"fit: slope={m:.2f}")
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.axvline(0, color="gray", linewidth=0.6)
    ax.set_xlabel("$F_{ext,x}$ (N)")
    ax.set_ylabel("Net $GRF_x$ (N)")
    ax.set_title("Friction GRF vs. external force")
    ax.legend(frameon=False, fontsize=8)

    # — Right: scatter f_ext_x vs CoP_x —
    ax2 = axes[1]
    for fx_ep, cop_ep in all_cop_x:
        # Remove body position drift by using CoP relative to body
        # CoP in world frame grows with forward motion; subtract mean
        cop_centered = cop_ep - cop_ep.mean()
        ax2.scatter(fx_ep[~np.isnan(fx_ep)][:len(cop_centered)],
                    cop_centered, s=2, alpha=0.25, color=C["alt"], linewidths=0)

    # stack for fit
    all_fx_c = np.concatenate([v[0] for v in all_cop_x])
    all_cop_c = np.concatenate([v[1] - v[1].mean() for v in all_cop_x])
    mask2 = np.isfinite(all_fx_c) & np.isfinite(all_cop_c)
    m2, b2 = np.polyfit(all_fx_c[mask2], all_cop_c[mask2], 1)
    xl2 = np.array([all_fx_c.min(), all_fx_c.max()])
    ax2.plot(xl2, m2*xl2 + b2, color=C["desired"], linewidth=1.5,
             label=f"fit: slope={m2:.3f}")
    ax2.axhline(0, color="gray", linewidth=0.6)
    ax2.axvline(0, color="gray", linewidth=0.6)
    ax2.set_xlabel("$F_{ext,x}$ (N)")
    ax2.set_ylabel("$CoP_x - \\bar{CoP}_x$ (m)")
    ax2.set_title("Center of Pressure drift vs. external force")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    save_fig(fig, "disturbance_grf_correlation")

    # Also print correlation coefficients
    r_grf = np.corrcoef(fext_x[mask], net_grfx[mask])[0, 1]
    r_cop = np.corrcoef(all_fx_c[mask2], all_cop_c[mask2])[0, 1]
    print(f"  Pearson r(f_ext_x, net_GRF_x) = {r_grf:.3f}")
    print(f"  Pearson r(f_ext_x, CoP_x)     = {r_cop:.3f}")


# ── Plot 2: Foothold residual vs |f_ext| ─────────────────────────────────────

def plot_foothold_correlation(log_eps, wbc_eps):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    LEG_COLORS = [C["fr"], C["fl"], C["hr"], C["hl"]]

    all_fmag, all_res = {leg: [] for leg in LEGS}, {leg: [] for leg in LEGS}

    for ep_i in range(len(log_eps)):
        fx = col_float(log_eps[ep_i], "applied_fx")
        fy = col_float(log_eps[ep_i], "applied_fy")
        fmag = np.sqrt(fx**2 + fy**2)
        for leg_i, leg in enumerate(LEGS):
            res = _foothold_residual_mag(log_eps[ep_i], leg_i)
            all_fmag[leg].append(fmag)
            all_res[leg].append(res)

    for leg in LEGS:
        all_fmag[leg] = np.concatenate(all_fmag[leg])
        all_res[leg]  = np.concatenate(all_res[leg])

    # — Left: scatter per leg —
    ax = axes[0]
    for leg_i, leg in enumerate(LEGS):
        ax.scatter(all_fmag[leg], all_res[leg], s=2, alpha=0.18,
                   color=LEG_COLORS[leg_i], linewidths=0, label=leg)
    ax.set_xlabel("$|F_{ext}|$ (N)")
    ax.set_ylabel("Foothold residual $|\\delta f|$")
    ax.set_title("Foothold residual vs. disturbance magnitude")
    ax.legend(frameon=False, fontsize=8, markerscale=4)

    # — Right: binned mean residual per leg —
    ax2 = axes[1]
    bins = np.linspace(0, 50, 11)
    bin_centres = 0.5 * (bins[:-1] + bins[1:])
    for leg_i, leg in enumerate(LEGS):
        fm = all_fmag[leg]
        res = all_res[leg]
        means = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (fm >= lo) & (fm < hi)
            means.append(res[mask].mean() if mask.sum() > 0 else np.nan)
        ax2.plot(bin_centres, means, color=LEG_COLORS[leg_i],
                 linewidth=1.5, marker="o", markersize=4, label=leg)

    ax2.set_xlabel("$|F_{ext}|$ (N)")
    ax2.set_ylabel("Mean foothold residual $|\\delta f|$")
    ax2.set_title("Mean foothold adaptation per disturbance bin")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    save_fig(fig, "disturbance_foothold_correlation")


# ── Plot 3: Speed vs |f_ext| ─────────────────────────────────────────────────

def plot_speed_correlation(log_eps, wbc_eps):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))

    all_fmag, all_vx = [], []
    for ep_i in range(len(log_eps)):
        fx = col_float(log_eps[ep_i], "applied_fx")
        fy = col_float(log_eps[ep_i], "applied_fy")
        vx = col_float(log_eps[ep_i], "x_velocity")
        all_fmag.append(np.sqrt(fx**2 + fy**2))
        all_vx.append(vx)

    fmag = np.concatenate(all_fmag)
    vx   = np.concatenate(all_vx)
    cmd_vx = float(load_csv(LOG_DISTURB)[1]["cmd_vel_x"])

    # — Left: scatter —
    ax = axes[0]
    ax.scatter(fmag, vx, s=2, alpha=0.20, color=C["actual"], linewidths=0)
    ax.axhline(cmd_vx, color=C["cmd"], linewidth=1.0, linestyle="--",
               label=f"cmd $v_x$={cmd_vx:.1f} m/s")
    mask = np.isfinite(fmag) & np.isfinite(vx)
    m, b = np.polyfit(fmag[mask], vx[mask], 1)
    xl = np.array([fmag.min(), fmag.max()])
    ax.plot(xl, m*xl + b, color=C["desired"], linewidth=1.5,
            label=f"fit: slope={m:.3f}")
    ax.set_xlabel("$|F_{ext}|$ (N)")
    ax.set_ylabel("Forward speed $v_x$ (m/s)")
    ax.set_title("Speed vs. disturbance magnitude")
    ax.legend(frameon=False, fontsize=8)

    # — Right: binned mean speed —
    ax2 = axes[1]
    bins = np.linspace(0, 50, 11)
    bin_centres = 0.5 * (bins[:-1] + bins[1:])
    means, stds = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask_b = (fmag >= lo) & (fmag < hi)
        if mask_b.sum() > 0:
            means.append(vx[mask_b].mean())
            stds.append(vx[mask_b].std())
        else:
            means.append(np.nan)
            stds.append(0.0)
    means = np.array(means)
    stds  = np.array(stds)
    ax2.plot(bin_centres, means, color=C["actual"], linewidth=1.5, marker="o", markersize=4)
    ax2.fill_between(bin_centres, means - stds, means + stds,
                     alpha=0.2, color=C["actual"])
    ax2.axhline(cmd_vx, color=C["cmd"], linewidth=1.0, linestyle="--",
                label=f"cmd {cmd_vx:.1f} m/s")
    ax2.set_xlabel("$|F_{ext}|$ (N)")
    ax2.set_ylabel("Mean $v_x$ (m/s)")
    ax2.set_title("Binned speed vs. disturbance")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    save_fig(fig, "disturbance_speed_correlation")


# ── Entry point ───────────────────────────────────────────────────────────────

def run():
    log_eps, wbc_eps = _load_episodes(LOG_DISTURB, WBC_DISTURB)
    print(f"  Loaded {len(log_eps)} episodes, "
          f"{len(log_eps[0])} log rows / {len(wbc_eps[0])} wbc rows each.")
    plot_grf_correlation(log_eps, wbc_eps)
    plot_foothold_correlation(log_eps, wbc_eps)
    plot_speed_correlation(log_eps, wbc_eps)


if __name__ == "__main__":
    run()
