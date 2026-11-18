"""
Thesis locomotion figures for the Alpha policy (RL-over-WBC), rebuilt from the
evaluation-harness traces rather than the January-2026 `0_log.csv` rollouts.

Why this script exists: the per-step CSV logging that produced `ct_gait/0_log.csv`
(action_*, reward_*, obs_* columns) was removed from humanoid.h by the Feb-2026
refactor `d614609`, so the old `plotting/plot_*.py` sources cannot be regenerated
for a current policy. The evaluation harness traces carry the same information
under different names -- crucially `RLPipelineRuntime_rl_dbg_action[0..23]`, the
full 24-dim policy action -- so every figure below is rebuilt from those.

Styling comes from evaluation/core/pubstyle.py so these figures form one visual
system with the journal figures (fig_j50, fig3_survival_heatmap, ...) rather than
carrying the older plotting/config.py look.

Run:  python3 src/controller/plotting/plot_alpha_thesis.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]   # ula/ repo root
EVALUATIONS = WORKSPACE / "evaluation"
if str(EVALUATIONS.parent) not in sys.path:
    sys.path.insert(0, str(EVALUATIONS.parent))

from evaluation.core import pubstyle as S  # noqa: E402
from evaluation.core import results as R  # noqa: E402
from src.controller.plotting.config import FIGURES_DIR as FIGURES  # noqa: E402

ALPHA = WORKSPACE / "data" / "alpha"
RESULTS = R.RESULTS_DIR / "20260805_alpha_vs_wbic_full4to72"

# Alpha trained as three successive PPO stages off one checkpoint chain; the
# environment config was byte-identical across them (only the LR changed), so
# they concatenate onto a single cumulative-step axis.
STAGES = [
    ("Stage 1  (lr $10^{-5}$)", ALPHA / "20260804_stage1" / "progress.csv"),
    ("Stage 2  (lr $10^{-6}$)",
     ALPHA / "backups/stage2_complete_20260805/logs/20260804_alpha_stage2/progress.csv"),
    ("Stage 3  (lr $10^{-6}$)",
     ALPHA / "backups/stage3a_complete_5m_20260805/logs"
             "/20260805_alpha_stage3a_lr1e6_5m/progress.csv"),
]

TRACE_NOFORCE = RESULTS / "rl_X" / "noforce" / "trace_run01.csv"
LEGS = ["FR", "FL", "HR", "HL"]
LEG_COLORS = [S.CONTROLLER_STYLE["B"][1], S.CONTROLLER_STYLE["X"][1],
              S.CONTROLLER_STYLE["Y"][1], S.CONTROLLER_STYLE["Z"][1]]

ACT = "RLPipelineRuntime_rl_dbg_action[{}]"
CMD_SPEED = 0.8  # m/s -- evaluation/core/initstate.py NOMINAL_SPEED


def _f(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_trace(path: Path) -> dict[str, list[float]]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"empty trace: {path}")
    return {k: [_f(r[k]) for r in rows] for k in rows[0]}


def smooth(y: list[float], w: int) -> list[float]:
    """Centered moving average, shrinking the window at the edges."""
    out = []
    for i in range(len(y)):
        lo, hi = max(0, i - w // 2), min(len(y), i + w // 2 + 1)
        seg = [v for v in y[lo:hi] if v == v]
        out.append(sum(seg) / len(seg) if seg else float("nan"))
    return out


# --------------------------------------------------------------------------
# 1. Training curves
# --------------------------------------------------------------------------
def fig_training_curves():
    import matplotlib.pyplot as plt

    stages, offset = [], 0.0
    for label, path in STAGES:
        if not path.exists():
            raise SystemExit(f"missing training log: {path}")
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        steps = [_f(r["time/total_timesteps"]) + offset for r in rows]
        rew = [_f(r["rollout/ep_rew_mean"]) for r in rows]
        eplen = [_f(r["rollout/ep_len_mean"]) for r in rows]
        stages.append((label, steps, rew, eplen))
        offset = steps[-1]

    fig, axes = plt.subplots(2, 1, sharex=True,
                             figsize=(S.FIG_WIDTH_THESIS_IN, 4.4))
    colors = [S.CONTROLLER_STYLE[k][1] for k in ("B", "X", "Y")]

    for ax, idx, ylabel in ((axes[0], 2, "Mean episode return"),
                            (axes[1], 3, "Mean episode length (steps)")):
        smoothed = []
        for (label, steps, rew, eplen), colour in zip(stages, colors):
            series = (rew, eplen)[idx - 2]
            sm = smooth(series, 9)
            smoothed += [v for v in sm if v == v]
            ax.plot(steps, series, color=colour, lw=0.8, alpha=0.35)
            ax.plot(steps, sm, color=colour, lw=1.8,
                    label=label if idx == 2 else None)
        for _, steps, _, _ in stages[:-1]:
            ax.axvline(steps[-1], color=S.BASELINE, lw=0.9, ls=(0, (4, 3)))
        # The first few updates of every stage report a rolling mean over a
        # part-filled episode buffer; letting that transient set the y-range
        # would squash the 45M-step trend the figure exists to show.
        lo, hi = min(smoothed), max(smoothed)
        pad = 0.18 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(ylabel, fontsize=10.5, color=S.INK)
        ax.grid(True, color=S.GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.tick_params(colors=S.INK_MUTED, labelsize=10)

    axes[1].set_xlabel("Cumulative environment steps", fontsize=10, color=S.INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Alpha training progress over three PPO stages",
                 fontsize=11, color=S.INK, y=0.98)
    fig.tight_layout(rect=(0, 0.055, 1, 0.955))
    S.savefig(fig, FIGURES / "training_curves")
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. Velocity tracking
# --------------------------------------------------------------------------
def fig_velocity_tracking(tr):
    import matplotlib.pyplot as plt

    t = tr["time"]
    vx = tr["MdlStateEstimator_vWorld[0]"]
    z = tr["MdlStateEstimator_p[2]"]

    fig, axes = plt.subplots(2, 1, sharex=True,
                             figsize=(S.FIG_WIDTH_THESIS_IN, 4.0))
    c = S.CONTROLLER_STYLE["X"][1]

    # Steady state only: the first ~3 s is the start-up transient from rest,
    # and averaging over it understates the settled tracking the text quotes.
    ss = [v for tv, v in zip(t, vx) if tv >= 3.0 and v == v]
    mean_vx = sum(ss) / len(ss)

    axes[0].plot(t, vx, color=c, lw=0.7, alpha=0.30)
    axes[0].plot(t, smooth(vx, 15), color=c, lw=1.8, label="Realized $v_x$")
    axes[0].axhline(CMD_SPEED, color=S.INK_MUTED, lw=1.2, ls=(0, (5, 3)),
                    label=f"Nominal command ({CMD_SPEED:.1f} m/s)")
    axes[0].axhline(mean_vx, color=S.INK_FAINT, lw=1.0, ls=":",
                    label=f"Steady-state mean ({mean_vx:.2f} m/s)")
    axes[0].set_ylabel("Forward velocity (m/s)", fontsize=10, color=S.INK)
    axes[0].legend(frameon=False, fontsize=10, loc="lower right", ncol=1)

    axes[1].plot(t, z, color=c, lw=1.4)
    ss_z = [v for tv, v in zip(t, z) if tv >= 3.0 and v == v]
    mean_z = sum(ss_z) / len(ss_z)
    axes[1].axhline(mean_z, color=S.INK_FAINT, lw=1.0, ls=":",
                    label=f"Mean height ({mean_z:.3f} m)")
    axes[1].set_ylabel("Body height $z$ (m)", fontsize=10, color=S.INK)
    axes[1].set_xlabel("Time (s)", fontsize=10, color=S.INK)
    axes[1].legend(frameon=False, fontsize=10, loc="lower right")

    for ax in axes:
        ax.grid(True, color=S.GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.tick_params(colors=S.INK_MUTED, labelsize=10)

    fig.suptitle("Undisturbed locomotion: velocity tracking and body height",
                 fontsize=11, color=S.INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    S.savefig(fig, FIGURES / "velocity_tracking")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Gait: contact raster + phase increment
# --------------------------------------------------------------------------
def fig_gait_analysis(tr, t0=4.0, t1=6.4):
    import matplotlib.pyplot as plt

    t = tr["time"]
    idx = [i for i, v in enumerate(t) if t0 <= v <= t1]
    ts = [t[i] for i in idx]
    dt = ts[1] - ts[0]

    fig, axes = plt.subplots(2, 1, sharex=True,
                             figsize=(S.FIG_WIDTH_THESIS_IN, 3.9),
                             gridspec_kw={"height_ratios": [1.15, 1.0]})

    for leg_i, (leg, colour) in enumerate(zip(LEGS, LEG_COLORS)):
        contact = tr[f"MdlStateEstimator_contact[{leg_i}]"]
        for i in idx:
            if contact[i] > 0.5:
                axes[0].barh(leg_i, dt, left=t[i], height=0.62,
                             color=colour, linewidth=0)
    axes[0].set_yticks(range(len(LEGS)))
    axes[0].set_yticklabels(LEGS, fontsize=10)
    axes[0].set_ylim(-0.6, len(LEGS) - 0.4)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Stance", fontsize=10, color=S.INK)

    dphi = tr[ACT.format(23)]
    axes[1].plot(ts, [dphi[i] for i in idx],
                 color=S.CONTROLLER_STYLE["X"][1], lw=1.3)
    vals = [dphi[i] for i in idx if dphi[i] == dphi[i]]
    axes[1].axhline(sum(vals) / len(vals), color=S.INK_FAINT, lw=1.0, ls=":",
                    label=f"mean {sum(vals)/len(vals):.3f}")
    axes[1].axhline(0.0, color=S.BASELINE, lw=0.9)
    axes[1].set_ylabel(r"Phase increment $a_\theta$", fontsize=10, color=S.INK)
    axes[1].set_xlabel("Time (s)", fontsize=10, color=S.INK)
    axes[1].legend(frameon=False, fontsize=10, loc="upper right")

    for ax in axes:
        ax.grid(True, axis="x", color=S.GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.tick_params(colors=S.INK_MUTED, labelsize=10)

    fig.suptitle("Gait structure and learned cadence modulation",
                 fontsize=11, color=S.INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    S.savefig(fig, FIGURES / "gait_analysis")
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Ground reaction forces
# --------------------------------------------------------------------------
def fig_forces(tr, t0=4.0, t1=6.4):
    import matplotlib.pyplot as plt

    t = tr["time"]
    idx = [i for i, v in enumerate(t) if t0 <= v <= t1]
    ts = [t[i] for i in idx]

    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True,
                             figsize=(S.FIG_WIDTH_THESIS_IN, 4.0))
    for leg_i, leg in enumerate(LEGS):
        ax = axes[leg_i // 2][leg_i % 2]
        des = tr[f"MdlWBIC_wbc_Fr_des[{3 * leg_i + 2}]"]
        act = tr[f"MdlWBIC_wbc_Fr[{3 * leg_i + 2}]"]
        ax.plot(ts, [des[i] for i in idx], color=S.INK_MUTED, lw=1.1,
                ls=(0, (4, 2)), label="Desired (WBC QP)")
        ax.plot(ts, [act[i] for i in idx],
                color=S.CONTROLLER_STYLE["X"][1], lw=1.2, label="Realized")
        ax.set_title(leg, fontsize=10, color=S.INK)
        ax.grid(True, color=S.GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.tick_params(colors=S.INK_MUTED, labelsize=10)

    for ax in axes[1]:
        ax.set_xlabel("Time (s)", fontsize=10, color=S.INK)
    for row in axes:
        row[0].set_ylabel("Vertical GRF $F_z$ (N)", fontsize=10, color=S.INK)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Desired vs. realized vertical ground reaction force",
                 fontsize=11, color=S.INK, y=0.985)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    S.savefig(fig, FIGURES / "forces_time_series")
    plt.close(fig)

    # ---- distribution over stance samples -------------------------------
    # Included at 0.86\textwidth in chapter5.tex; design at that physical
    # width so LaTeX does not shrink the labels.
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    data = []
    for leg_i in range(len(LEGS)):
        contact = tr[f"MdlStateEstimator_contact[{leg_i}]"]
        fz = tr[f"MdlWBIC_wbc_Fr[{3 * leg_i + 2}]"]
        data.append([v for c, v in zip(contact, fz) if c > 0.5 and v == v])
    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    medianprops={"color": S.INK, "linewidth": 1.3},
                    flierprops={"marker": ".", "markersize": 2.5,
                                "markerfacecolor": S.INK_FAINT,
                                "markeredgecolor": "none", "alpha": 0.45})
    for patch, colour in zip(bp["boxes"], LEG_COLORS):
        patch.set_facecolor(colour)
        patch.set_alpha(0.55)
        patch.set_edgecolor(S.INK_MUTED)
    for part in ("whiskers", "caps"):
        for artist in bp[part]:
            artist.set_color(S.INK_MUTED)
    ax.set_xticklabels(LEGS, fontsize=10)
    ax.set_ylabel("Vertical GRF $F_z$ (N)", fontsize=10, color=S.INK)
    ax.set_xlabel("Leg (stance-phase samples only)", fontsize=10, color=S.INK)
    ax.grid(True, axis="y", color=S.GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(S.GRID)
    ax.tick_params(colors=S.INK_MUTED, labelsize=10)
    ax.set_title("Stance-phase vertical GRF distribution per leg",
                 fontsize=11, color=S.INK)
    fig.tight_layout()
    S.savefig(fig, FIGURES / "forces_distribution")
    plt.close(fig)


# --------------------------------------------------------------------------
# 5. Foothold residuals
# --------------------------------------------------------------------------
def fig_footholds(tr, t0=4.0, t1=6.4):
    import matplotlib.pyplot as plt

    t = tr["time"]
    idx = [i for i, v in enumerate(t) if t0 <= v <= t1]
    ts = [t[i] for i in idx]

    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True,
                             figsize=(S.FIG_WIDTH_THESIS_IN, 4.0))
    for leg_i, leg in enumerate(LEGS):
        ax = axes[leg_i // 2][leg_i % 2]
        dx = tr[ACT.format(15 + 2 * leg_i)]
        dy = tr[ACT.format(16 + 2 * leg_i)]
        contact = tr[f"MdlStateEstimator_contact[{leg_i}]"]
        for i in idx:
            if contact[i] <= 0.5:
                ax.axvspan(t[i], t[i] + (ts[1] - ts[0]),
                           color=S.GRID, alpha=0.55, linewidth=0)
        ax.plot(ts, [dx[i] for i in idx],
                color=S.CONTROLLER_STYLE["B"][1], lw=1.2, label=r"$\delta x$")
        ax.plot(ts, [dy[i] for i in idx],
                color=S.CONTROLLER_STYLE["X"][1], lw=1.2, ls=(0, (4, 2)),
                label=r"$\delta y$")
        ax.axhline(0.0, color=S.BASELINE, lw=0.9)
        ax.set_title(leg, fontsize=10, color=S.INK)
        ax.grid(True, color=S.GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.tick_params(colors=S.INK_MUTED, labelsize=10)

    for ax in axes[1]:
        ax.set_xlabel("Time (s)", fontsize=10, color=S.INK)
    for row in axes:
        row[0].set_ylabel("Residual (norm.)", fontsize=10, color=S.INK)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Foothold residuals (shaded: swing phase)",
                 fontsize=11, color=S.INK, y=0.985)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    S.savefig(fig, FIGURES / "footholds_time_series")
    plt.close(fig)

    # ---- distribution over swing samples --------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(S.FIG_WIDTH_THESIS_IN, 2.9),
                            sharey=True)
    for axis_i, (ax, name) in enumerate(zip(axes, (r"$\delta x$", r"$\delta y$"))):
        data = []
        for leg_i in range(len(LEGS)):
            res = tr[ACT.format(15 + 2 * leg_i + axis_i)]
            contact = tr[f"MdlStateEstimator_contact[{leg_i}]"]
            data.append([v for c, v in zip(contact, res)
                         if c <= 0.5 and v == v])
        parts = ax.violinplot(data, showmedians=True, widths=0.75)
        for body, colour in zip(parts["bodies"], LEG_COLORS):
            body.set_facecolor(colour)
            body.set_alpha(0.55)
            body.set_edgecolor(S.INK_MUTED)
        for key in ("cbars", "cmins", "cmaxes", "cmedians"):
            if key in parts:
                parts[key].set_color(S.INK_MUTED)
                parts[key].set_linewidth(1.0)
        ax.axhline(0.0, color=S.BASELINE, lw=0.9)
        ax.set_xticks(range(1, len(LEGS) + 1))
        ax.set_xticklabels(LEGS, fontsize=10)
        ax.set_title(name, fontsize=10, color=S.INK)
        ax.grid(True, axis="y", color=S.GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.tick_params(colors=S.INK_MUTED, labelsize=10)
    axes[0].set_ylabel("Residual (norm.)", fontsize=10, color=S.INK)
    fig.suptitle("Foothold residual distribution over swing samples",
                 fontsize=11, color=S.INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    S.savefig(fig, FIGURES / "footholds_distribution")
    plt.close(fig)


# --------------------------------------------------------------------------
# 6. Disturbance response correlations (random-push run)
# --------------------------------------------------------------------------
RANDOM_RUN = R.RESULTS_DIR / "20260805_alpha_vs_wbic_random_rpy"


def _pool(tag: str) -> dict[str, list[float]]:
    """Concatenate every archived trace for one controller's random-push cell."""
    paths = sorted((RANDOM_RUN / tag / "random_disturbance").glob("trace_run*.csv"))
    if not paths:
        raise SystemExit(f"no random-disturbance traces for {tag}")
    pooled: dict[str, list[float]] = {}
    for path in paths:
        tr = load_trace(path)
        for key, values in tr.items():
            pooled.setdefault(key, []).extend(values)
    return pooled


def _lsq(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else float("nan")
    return slope, my - slope * mx


def _binned(xs, ys, edges):
    out = []
    for lo, hi in zip(edges, edges[1:]):
        vals = [y for x, y in zip(xs, ys) if lo <= x < hi]
        if len(vals) >= 20:
            m = sum(vals) / len(vals)
            out.append(((lo + hi) / 2, m))
    return out


def fig_disturbance_correlation():
    import matplotlib.pyplot as plt

    series = [("wbic", "B"), ("rl_X", "X")]
    # Keep the three panels at the thesis text width.  The controller names
    # are too long to sit inside these narrow axes at a print-readable size,
    # so their legend is placed in dedicated space below the panels.
    fig, axes = plt.subplots(1, 3, figsize=(S.FIG_WIDTH_THESIS_IN, 3.35))
    force_handles = []

    for tag, key in series:
        tr = _pool(tag)
        label, colour = S.THESIS_CONTROLLER_LABEL[key], S.CONTROLLER_STYLE[key][1]
        fx = tr["MdlSimDriver_external_force_applied_world[0]"]
        grf_x = [sum(tr[f"MdlWBIC_wbc_Fr[{3 * leg}]"][i] for leg in range(4))
                 for i in range(len(fx))]
        fmag = [(a * a + b * b + c * c) ** 0.5 for a, b, c in zip(
            fx, tr["MdlSimDriver_external_force_applied_world[1]"],
            tr["MdlSimDriver_external_force_applied_world[2]"])]
        vx = tr["MdlStateEstimator_vWorld[0]"]

        # -- panel 1: net horizontal GRF vs applied force -------------------
        pts = [(a, b) for a, b in zip(fx, grf_x)
               if a == a and b == b and abs(a) > 1e-6]
        if pts:
            xs, ys = zip(*pts)
            axes[0].scatter(xs, ys, s=1.4, color=colour, alpha=0.10,
                            linewidths=0)
            slope, icpt = _lsq(list(xs), list(ys))
            grid = [min(xs), max(xs)]
            line, = axes[0].plot(
                grid, [slope * g + icpt for g in grid], color=colour, lw=1.7,
                label=f"{label} (slope {slope:+.2f})")
            force_handles.append(line)

    # Panels 2-3 come from the impulse sweep, not the random-push run: the
    # random condition is capped at ~12 N (see _curriculum_scale in
    # MdlSimDriver), far too narrow a range to show a dose-response, whereas
    # the sweep spans 4-84 N.s. Survivors only -- a failed episode ends early,
    # so its "peak action" is not comparable to a completed recovery.
    #
    # ONE direction only. Pooling all six across J changes which directions
    # still have survivors as J grows (past ~40 N.s essentially only `down`
    # does), so a pooled curve bends from a composition shift rather than from
    # the policy's actual response. `fwd` keeps survivors from 4 to 60 N.s.
    SWEEP_DIR = "fwd"
    for direction_metric, ax, ylabel, title in (
            ("footstep", axes[1], "Peak foothold action (norm.)",
             "Foothold response"),
            ("vres", axes[2], "Peak velocity-residual (norm.)",
             "Velocity-residual response")):
        by_j: dict[float, list[float]] = {}
        for cell in sorted((RESULTS / "rl_X").glob("*Ns")):
            match = re.match(r"([a-z]+)_(\d+)Ns", cell.name)
            if not match or match.group(1) != SWEEP_DIR:
                continue
            summary = cell / "summary.csv"
            if not summary.exists():
                continue
            with summary.open() as fh:
                eps = [r for r in csv.DictReader(fh) if r.get("survived") == "1"]
            if len(eps) < 5:
                continue
            for row in eps:
                if direction_metric == "footstep":
                    vals = [_f(row[f"peak_action_footstep_{leg}"])
                            for leg in ("fl", "fr", "rl", "rr")]
                    value = sum(vals) / len(vals)
                else:
                    value = _f(row["peak_action_vres_xy"])
                if value == value:
                    by_j.setdefault(float(match.group(2)), []).append(value)
        pts = sorted((j, sum(v) / len(v)) for j, v in by_j.items() if len(v) >= 15)
        if pts:
            jx, jy = zip(*pts)
            ax.plot(jx, jy, color=S.CONTROLLER_STYLE["X"][1], lw=1.7,
                    marker="s", ms=3.6, mec="white", mew=0.8)
        ax.set_ylabel(ylabel, fontsize=10, color=S.INK)
        ax.set_title(title, fontsize=10.5, color=S.INK)
        ax.set_xlabel("Impulse $J$ (N$\\cdot$s)", fontsize=10, color=S.INK)

    axes[0].axhline(0, color=S.BASELINE, lw=0.9)
    axes[0].axvline(0, color=S.BASELINE, lw=0.9)
    axes[0].set_xlabel("Applied $F_{ext,x}$ (N)", fontsize=10, color=S.INK)
    axes[0].set_ylabel("Net GRF $x$ (N)", fontsize=10, color=S.INK)
    axes[0].set_title("Force opposition", fontsize=10.5, color=S.INK)

    for ax in axes:
        ax.grid(True, color=S.GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.tick_params(colors=S.INK_MUTED, labelsize=10)

    fig.suptitle("Disturbance response: force opposition and action-channel usage",
                 fontsize=10.5, color=S.INK, y=0.995)
    fig.legend(force_handles, [h.get_label() for h in force_handles],
               loc="lower center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.015), columnspacing=1.5,
               handlelength=2.4)
    fig.tight_layout(rect=(0, 0.13, 1, 0.93), w_pad=0.8)
    S.savefig(fig, FIGURES / "disturbance_correlation")
    plt.close(fig)


def main():
    S.apply_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    if not TRACE_NOFORCE.exists():
        raise SystemExit(f"missing trace: {TRACE_NOFORCE}")
    tr = load_trace(TRACE_NOFORCE)
    fig_training_curves()
    fig_velocity_tracking(tr)
    fig_gait_analysis(tr)
    fig_forces(tr)
    fig_footholds(tr)
    fig_disturbance_correlation()
    print(f"\nFigures written to {FIGURES}")


if __name__ == "__main__":
    main()
