#!/usr/bin/env python3
"""
journal_plots.py — Publication figures beyond survival/J50: tracking, effort,
and representative recovery traces.

  fig_tracking.{pdf,png}         undisturbed-walking position/orientation tracking RMSE
  fig_effort.{pdf,png}           joint torque, mechanical power, CoT, recovery energy
                                  -- power and CoT are two views of the same underlying
                                  mechanical-energy quantity (CoT is power normalized by
                                  weight and distance), so they live in one figure as
                                  adjacent panels instead of being split across separate
                                  figures where a reader would have to hold the connection
                                  in their head.
  fig_recovery_traces.{pdf,png}  height/roll/pitch actual (vs commanded) around a push

Data sources:
  $ULA_EVAL_ANALYSIS/<run>/journal_metrics_long.csv
                                             aggregated stats (see journal_metrics.py)
                                             -- feeds fig_tracking, fig_effort
  $ULA_EVAL_RESULTS/<run>/<tag>/<cell>/trace_run*.csv
                                             per-episode timeseries (always archived)
                                             -- feeds fig_recovery_traces

Both roots default to the gitignored data/evaluation/ tree; see
evaluation/README.md for the environment variables.

fig_tracking and fig_effort need episodes collected with the
torque/tracking-instrumented harness (see README "Journal metrics"). If
journal_metrics_long.csv has no usable (non-NaN) rows for a figure's metrics,
that figure is SKIPPED with a clear message -- never drawn empty or filled
with placeholder numbers.

fig_recovery_traces works on any run, old or new, since traces are archived
unconditionally. Caveat: the RL runtime never populates the MPC command
channels (MdlConvexMPC_mpc_body_{pos,rpy}_cmd) -- it doesn't run MdlConvexMPC
-- so only WBIC panels can show an actual-vs-commanded overlay; RL panels show
actual state only. The same gap means core/metrics.py's tracking_* fields are
NaN for every RL episode today, not just for old runs -- see README.

Usage:
  python3 journal_plots.py --run <results-folder>
  python3 journal_plots.py --run <results-folder> --direction fwd \\
      --impulses 8:Low 16:"Near J50" 36:Beyond
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root

from evaluation.core import results as R  # noqa: E402
from evaluation.core import pubstyle as S  # noqa: E402
from evaluation.core import metrics as M  # noqa: E402

ANALYSIS_DIR = R.ANALYSIS_DIR

DEFAULT_TAGS = ["wbic", "rl_rudin", "rl_ours"]


def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# --- journal_metrics_long.csv loading ---------------------------------------

def load_long(path: Path) -> List[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found -- run `python3 run.py analyse --run <run>` first"
        )
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def stat(rows: List[dict], controller: str, metric: str,
         condition: str = "noforce") -> Optional[Dict[str, float]]:
    """Aggregated {mean, lo, hi, n} for one (controller, condition, metric)."""
    for row in rows:
        if (row["controller"] == controller and row["condition"] == condition
                and row["metric"] == metric):
            mean = _f(row["mean"])
            if mean is None:
                return None
            return {"mean": mean, "lo": _f(row["ci95_lo"]), "hi": _f(row["ci95_hi"]),
                     "n": row["n"]}
    return None


def _present_tags(rows: List[dict], tags: Sequence[str]) -> List[str]:
    have = {row["controller"] for row in rows}
    return [t for t in tags if t in have]


def mean_across_cells(rows: List[dict], controller: str, metric: str,
                      condition: str = "disturbance") -> Optional[Dict[str, float]]:
    """Unweighted mean of a per-cell aggregate metric across every matching
    (controller, condition) cell -- journal_metrics_long.csv has one row per
    (controller, cell, condition, metric), so a single `stat()` lookup would
    silently return whichever cell happens to appear first in the file."""
    means = [_f(row["mean"]) for row in rows
             if row["controller"] == controller and row["condition"] == condition
             and row["metric"] == metric and _f(row["mean"]) is not None]
    if not means:
        return None
    return {"mean": sum(means) / len(means), "lo": None, "hi": None, "n": len(means)}


# --- grouped-bar helper ------------------------------------------------------

def _grouped_bars(ax, groups: Sequence[str], tags: Sequence[str],
                  value_fn, unit_scale: float = 1.0, thesis: bool = False):
    """One bar per (group, tag); tag -> color/label from pubstyle. Whisker CI
    from value_fn's (lo, hi); missing values leave a gap, never a zero bar."""
    n = len(tags)
    group_w = 0.72
    bar_w = group_w / n * 0.82   # narrower than the slot: visible gap, no border
    x = np.arange(len(groups))
    for i, tag in enumerate(tags):
        label, color, _marker, _dash = S.controller_style(tag, thesis=thesis)
        offset = (i - (n - 1) / 2.0) * (group_w / n)
        heights, los, his = [], [], []
        for g in groups:
            v = value_fn(tag, g)
            if v is None:
                heights.append(np.nan); los.append(np.nan); his.append(np.nan)
                continue
            heights.append(v["mean"] * unit_scale)
            los.append(v["lo"] * unit_scale if v["lo"] is not None else np.nan)
            his.append(v["hi"] * unit_scale if v["hi"] is not None else np.nan)
        heights = np.array(heights)
        xs = x + offset
        ax.bar(xs, heights, width=bar_w, color=color, label=label, zorder=3)
        los = np.array(los); his = np.array(his)
        has_ci = ~np.isnan(los) & ~np.isnan(his)
        if has_ci.any():
            yerr = np.vstack([heights[has_ci] - los[has_ci],
                              his[has_ci] - heights[has_ci]])
            ax.errorbar(xs[has_ci], heights[has_ci], yerr=yerr, fmt="none",
                        ecolor=S.INK_MUTED, elinewidth=1.1, capsize=2.5,
                        capthick=1.1, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.grid(True, axis="y", lw=0.6)
    ax.set_axisbelow(True)


# --- Figure: position/orientation tracking (undisturbed walking) ----------

def fig_tracking(long_rows: List[dict], tags: Sequence[str], out: Path,
                 thesis: bool = False) -> bool:
    tags = _present_tags(long_rows, tags)
    pos_axes = ["x", "y", "z"]
    rpy_axes = ["roll", "pitch", "yaw"]
    pos_metric = lambda a: f"tracking_pos_rmse_{a}_m"
    rpy_metric = lambda a: f"tracking_rpy_rmse_{a}_rad"
    have_pos = any(stat(long_rows, t, pos_metric(a)) for t in tags for a in pos_axes)
    have_rpy = any(stat(long_rows, t, rpy_metric(a)) for t in tags for a in rpy_axes)
    if not (have_pos or have_rpy):
        print(f"[journal_plots] no tracking data for {tags} in the supplied "
              "journal_metrics_long.csv -- collect noforce episodes with the "
              "current harness (see README 'Journal metrics'); skipping "
              "fig_tracking.")
        return False

    S.apply_style()
    width = S.FIG_WIDTH_THESIS_IN if thesis else S.FIG_WIDTH_2COL_IN
    fig, axes = plt.subplots(1, 2, figsize=(width * 2 / 3, 2.6))

    _grouped_bars(axes[0], ["X", "Y", "Z"], tags,
                 lambda tag, g: stat(long_rows, tag, pos_metric(g.lower())),
                 thesis=thesis)
    axes[0].set_ylabel("Position RMSE (m)", color=S.INK_MUTED)
    axes[0].set_title("Body position tracking", color=S.INK, fontsize=S.BASE_FONT_PT)

    _grouped_bars(axes[1], ["Roll", "Pitch", "Yaw"], tags,
                 lambda tag, g: stat(long_rows, tag, rpy_metric(g.lower())),
                 unit_scale=180.0 / math.pi, thesis=thesis)
    axes[1].set_ylabel("Orientation RMSE (deg)", color=S.INK_MUTED)
    axes[1].set_title("Body orientation tracking", color=S.INK, fontsize=S.BASE_FONT_PT)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(tags),
              bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.suptitle("Undisturbed-walking tracking accuracy", y=1.04, color=S.INK)
    fig.tight_layout()
    S.savefig(fig, out)
    return True


# --- Figure: joint torque, mechanical power, CoT, recovery energy ----------

def fig_effort(long_rows: List[dict], tags: Sequence[str], out: Path,
              thesis: bool = False) -> bool:
    """Power and CoT are two views of the same mechanical-energy quantity
    (CoT is power normalized by weight and distance travelled), so they sit
    as adjacent panels here rather than in separate figures."""
    tags = _present_tags(long_rows, tags)
    have_torque = any(stat(long_rows, t, "torque_rms_Nm") for t in tags)
    have_power = any(stat(long_rows, t, "mech_power_abs_mean_W") for t in tags)
    have_cot = any(stat(long_rows, t, "mechanical_cot_abs") for t in tags)
    if not (have_torque or have_power or have_cot):
        print(f"[journal_plots] no torque/power/CoT data for {tags} in the supplied "
              "journal_metrics_long.csv -- collect episodes with the current "
              "harness (see README 'Journal metrics'); skipping fig_effort.")
        return False

    S.apply_style()
    base_width = S.FIG_WIDTH_THESIS_IN if thesis else S.FIG_WIDTH_2COL_IN
    if thesis:
        # Four panels in one row were reduced to about 75% at thesis text
        # width, leaving 6--7 pt effective labels.  A compact 2x2 arrangement
        # preserves every metric while keeping the typography at print size.
        fig, axes_grid = plt.subplots(2, 2, figsize=(base_width, 4.1))
        axes = axes_grid.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(base_width * 4 / 3, 2.6))

    _grouped_bars(axes[0], ["Abad", "Hip", "Knee"], tags,
                 lambda tag, g: stat(long_rows, tag, f"torque_rms_{g.lower()}_Nm"),
                 thesis=thesis)
    axes[0].set_ylabel("RMS torque (N·m)", color=S.INK_MUTED)
    axes[0].set_title("Joint torque by group", color=S.INK, fontsize=S.BASE_FONT_PT)

    _grouped_bars(axes[1], ["Abs mean", "Positive mean"], tags,
                 lambda tag, g: stat(long_rows, tag,
                                     "mech_power_abs_mean_W" if g == "Abs mean"
                                     else "mech_power_positive_mean_W"),
                 thesis=thesis)
    axes[1].set_ylabel("Mechanical power (W)", color=S.INK_MUTED)
    axes[1].set_title("Mechanical power", color=S.INK, fontsize=S.BASE_FONT_PT)

    _grouped_bars(axes[2], ["Abs", "Positive-only"], tags,
                 lambda tag, g: stat(long_rows, tag,
                                     "mechanical_cot_abs" if g == "Abs"
                                     else "mechanical_cot_positive"),
                 thesis=thesis)
    axes[2].set_ylabel("Mechanical CoT (dimensionless)", color=S.INK_MUTED)
    axes[2].set_title("Cost of transport", color=S.INK, fontsize=S.BASE_FONT_PT)

    # Mean recovery-energy excess over whatever disturbance cells are present.
    # A full paper figure would show this as a function of impulse; this bar
    # is a single-number summary until more sweep data exists.
    def recovery_mean(tag, g):
        metric = ("recovery_energy_excess_abs_J" if g == "Abs" else
                  "recovery_energy_excess_positive_J")
        return mean_across_cells(long_rows, tag, metric, condition="disturbance")

    _grouped_bars(axes[3], ["Abs", "Positive"], tags, recovery_mean, thesis=thesis)
    axes[3].set_ylabel("Recovery energy excess (J)", color=S.INK_MUTED)
    axes[3].set_title("Push-recovery energy cost", color=S.INK,
                      fontsize=S.BASE_FONT_PT)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(tags),
              bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.suptitle("Mechanical effort, cost of transport, and recovery energy",
                 y=1.04, color=S.INK)
    fig.tight_layout()
    S.savefig(fig, out)
    return True


# --- Figure: response to a sustained train of random pushes (matches training) --

def fig_random_disturbance(long_rows: List[dict], tags: Sequence[str],
                           out: Path, thesis: bool = False) -> bool:
    """RP orientation and joint effort under core/forces.py's mode="random"
    condition (independent per-axis pushes redrawn every on+off window,
    matching the training disturbance distribution) -- distinct from the
    single-isolated-pulse impulse sweep the other figures cover."""
    tags = _present_tags(long_rows, tags)
    cond = "random_disturbance"
    have_rpy = any(stat(long_rows, t, f"peak_{a}_abs", condition=cond)
                  for t in tags for a in ("roll", "pitch", "yaw"))
    have_torque = any(stat(long_rows, t, "torque_rms_Nm", condition=cond)
                      for t in tags)
    if not (have_rpy or have_torque):
        print(f"[journal_plots] no {cond!r} data for {tags} in the supplied "
              "journal_metrics_long.csv -- collect episodes with "
              "`run.py random` first; skipping fig_random_disturbance.")
        return False

    S.apply_style()
    base_width = S.FIG_WIDTH_THESIS_IN if thesis else S.FIG_WIDTH_2COL_IN
    if thesis:
        # Keep the four metric groups readable at the thesis text width.
        fig, axes_grid = plt.subplots(2, 2, figsize=(base_width, 4.1))
        axes = axes_grid.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(base_width * 4 / 3, 2.6))

    _grouped_bars(axes[0], ["Roll", "Pitch", "Yaw"], tags,
                 lambda tag, g: stat(long_rows, tag, f"peak_{g.lower()}_abs",
                                     condition=cond),
                 unit_scale=180.0 / math.pi, thesis=thesis)
    axes[0].set_ylabel("Peak |angle| (deg)", color=S.INK_MUTED)
    axes[0].set_title("Peak orientation\n(magnitude -- direction is symmetric)",
                      color=S.INK, fontsize=S.BASE_FONT_PT)

    _grouped_bars(axes[1], ["Roll", "Pitch", "Yaw"], tags,
                 lambda tag, g: stat(long_rows, tag,
                                     f"tracking_rpy_rmse_{g.lower()}_rad",
                                     condition=cond),
                 unit_scale=180.0 / math.pi, thesis=thesis)
    axes[1].set_ylabel("Tracking RMSE (deg)", color=S.INK_MUTED)
    axes[1].set_title("Orientation tracking\n(commanded roll/pitch = 0)",
                      color=S.INK, fontsize=S.BASE_FONT_PT)

    _grouped_bars(axes[2], ["Abad", "Hip", "Knee"], tags,
                 lambda tag, g: stat(long_rows, tag, f"torque_rms_{g.lower()}_Nm",
                                     condition=cond), thesis=thesis)
    axes[2].set_ylabel("RMS torque (N·m)", color=S.INK_MUTED)
    axes[2].set_title("Joint torque by group", color=S.INK, fontsize=S.BASE_FONT_PT)

    _grouped_bars(axes[3], ["Abs mean", "Positive mean"], tags,
                 lambda tag, g: stat(long_rows, tag,
                                     "mech_power_abs_mean_W" if g == "Abs mean"
                                     else "mech_power_positive_mean_W",
                                     condition=cond), thesis=thesis)
    axes[3].set_ylabel("Mechanical power (W)", color=S.INK_MUTED)
    axes[3].set_title("Mechanical power", color=S.INK, fontsize=S.BASE_FONT_PT)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(tags),
              bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.suptitle("Response to a sustained train of random pushes (training distribution)",
                 y=1.04, color=S.INK)
    fig.tight_layout()
    S.savefig(fig, out)
    return True


# --- Figure: representative recovery traces (real per-episode timeseries) --

def _cell_name(direction: str, impulse_ns: float) -> str:
    return f"{direction}_{int(impulse_ns):02d}Ns" if float(impulse_ns).is_integer() \
        else f"{direction}_{impulse_ns:g}Ns".replace(".", "p")


def _load_trace(test: str, tag: str, cell: str) -> Optional[List[dict]]:
    base = R.cell_dir(test, tag, cell)
    candidates = sorted(base.glob("trace_run*.csv"))
    if not candidates:
        return None
    with open(candidates[0], newline="") as f:
        return list(csv.DictReader(f))


def _series(rows: List[dict], col: str, scale: float = 1.0) -> np.ndarray:
    return np.array([v * scale if (v := _f(row.get(col))) is not None else np.nan
                     for row in rows])


def _cmd_cols(rows: Optional[List[dict]]) -> Optional[Tuple[str, str]]:
    """(pos_cmd_col_fmt, rpy_cmd_col_fmt) for whichever controller logged this
    trace -- WBIC's MdlConvexMPC or RL's MdlRLLocomotionState. Mirrors the
    same source-detection core/metrics.py::_tracking() uses, so this figure
    stops silently dropping RL's own commanded reference the moment
    core/trace.py started archiving it (see MdlRLLocomotionState.cc)."""
    if not rows:
        return None
    row0 = rows[0]
    if row0.get(M.COL_POS_CMD.format(0)) not in (None, ""):
        return M.COL_POS_CMD, M.COL_RPY_CMD
    if row0.get(M.COL_POS_CMD_RL.format(0)) not in (None, ""):
        return M.COL_POS_CMD_RL, M.COL_RPY_CMD_RL
    return None


def fig_recovery_traces(test: str, tags: Sequence[str], direction: str,
                        tiers: Sequence[Tuple[str, float]], out: Path,
                        t_before: float = 0.5, t_after: float = 4.0,
                        thesis: bool = False) -> bool:
    """height / roll / pitch, actual vs. commanded for every controller that
    logged a command channel (WBIC's MdlConvexMPC, RL's MdlRLLocomotionState),
    around a push in *direction* at each impulse in *tiers* =
    [(panel_label, impulse_Ns), ...]."""
    panels = []
    for tier_label, impulse_ns in tiers:
        cell = "noforce" if impulse_ns == 0 else _cell_name(direction, impulse_ns)
        traces = {}
        for tag in tags:
            rows = _load_trace(test, tag, cell)
            if rows:
                traces[tag] = rows
        if traces:
            panels.append((tier_label, impulse_ns, traces))
        else:
            print(f"[journal_plots] no archived trace for {cell!r} in any of "
                 f"{list(tags)}; skipping that column of fig_recovery_traces.")
    if not panels:
        print(f"[journal_plots] no archived traces found for direction={direction!r} "
             f"in run {test!r}; skipping fig_recovery_traces.")
        return False

    S.apply_style(12)
    # (ylabel, actual_col, cmd_kind, cmd_index, scale). cmd_kind/cmd_index
    # pick the right entry out of whichever (pos_cmd, rpy_cmd) format-string
    # pair _cmd_cols() finds for that controller's own trace.
    row_specs = [
        ("Height (m)", "MdlStateEstimator_p[2]", "pos", 2, 1.0),
        ("Roll (deg)", "MdlStateEstimator_rpy[0]", "rpy", 0, 180.0 / math.pi),
        ("Pitch (deg)", "MdlStateEstimator_rpy[1]", "rpy", 1, 180.0 / math.pi),
    ]
    ncols = len(panels)
    col_width = (S.FIG_WIDTH_THESIS_IN / 3) if thesis else 2.6
    fig, axes = plt.subplots(3, ncols, figsize=(col_width * ncols, 5.4),
                             squeeze=False, sharex=True)
    any_cmd = False
    for col, (tier_label, impulse_ns, traces) in enumerate(panels):
        for row, (ylabel, actual_col, cmd_kind, cmd_idx, scale) in enumerate(row_specs):
            ax = axes[row][col]
            ax.axvspan(0, 0.2, color=S.GRID, alpha=0.6, zorder=0, lw=0)
            for tag in tags:
                rows = traces.get(tag)
                if not rows:
                    continue
                # 0 until the push latches it, so the onset is the maximum.
                onset = max(_f(r.get(M.ONSET_COLUMN)) or 0.0 for r in rows)
                t = _series(rows, M.SIM_TIME_COL)
                t_rel = t - onset
                mask = (t_rel >= -t_before) & (t_rel <= t_after)
                label, color, _marker, _dash = S.controller_style(tag, thesis=thesis)
                actual = _series(rows, actual_col, scale)
                ax.plot(t_rel[mask], actual[mask], color=color, lw=1.6, zorder=3)
                cmd_cols = _cmd_cols(rows)
                if cmd_cols:
                    pos_fmt, rpy_fmt = cmd_cols
                    cmd_col = (pos_fmt if cmd_kind == "pos" else rpy_fmt).format(cmd_idx)
                    cmd = _series(rows, cmd_col, scale)
                    if np.isfinite(cmd).any():
                        ax.plot(t_rel[mask], cmd[mask], color=color, lw=1.0,
                               ls="--", alpha=0.55, zorder=2)
                        any_cmd = True
            ax.grid(True, lw=0.5)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel(ylabel, color=S.INK_MUTED, fontsize=11)
            if row == 0:
                ax.set_title(f"{tier_label} ({impulse_ns:g} N·s)", color=S.INK,
                            fontsize=12)
            if row == len(row_specs) - 1:
                ax.set_xlabel("Time since onset (s)", color=S.INK_MUTED,
                             fontsize=11)
    handles = [plt.Line2D([], [], color=S.controller_style(t, thesis=thesis)[1], lw=1.8,
                          label=S.controller_style(t, thesis=thesis)[0]) for t in tags]
    if any_cmd:
        handles.append(plt.Line2D([], [], color=S.INK_MUTED, lw=1.0, ls="--",
                                  alpha=0.7, label="Commanded (each controller's own reference)"))
    fig.legend(handles=handles, loc="lower center",
              ncol=min(len(handles), 2 if thesis else 4), frameon=False,
              bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Representative recovery traces, {direction} push  "
                "(shaded: 0.2 s pulse)", y=1.02, color=S.INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    S.savefig(fig, out)
    return True


# --- CLI ---------------------------------------------------------------------

def _parse_tiers(specs: Sequence[str]) -> List[Tuple[str, float]]:
    """'8:Low' -> ('Low', 8.0); '16' -> ('16 N·s', 16.0)."""
    out = []
    for spec in specs:
        if ":" in spec:
            mag, label = spec.split(":", 1)
        else:
            mag, label = spec, f"{spec} N·s"
        out.append((label, float(mag)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="results run folder")
    ap.add_argument("--controllers", nargs="+", default=DEFAULT_TAGS,
                    help="results-dir tags, e.g. wbic rl_rudin rl_ours")
    ap.add_argument("--direction", default="fwd",
                    help="push direction for fig_recovery_traces")
    ap.add_argument("--impulses", nargs="+", default=["8:Low", "16:Near J50", "36:Beyond"],
                    help="'J:label' tiers for fig_recovery_traces")
    ap.add_argument("--long-csv", default=None,
                    help="override path to journal_metrics_long.csv")
    ap.add_argument("--thesis", action="store_true",
                    help="msc-thesis wording (Baseline/Proposed) and figure "
                         "width matched to the thesis's ~5.9in text width, "
                         "instead of the paper's two-column journal sizing. "
                         "Written to $ULA_EVAL_ANALYSIS/<run>/thesis/ so paper "
                         "figures are untouched.")
    args = ap.parse_args(argv)

    out_dir = ANALYSIS_DIR / args.run
    if args.thesis:
        out_dir = out_dir / "thesis"
    out_dir.mkdir(parents=True, exist_ok=True)

    long_csv = (Path(args.long_csv) if args.long_csv
                else ANALYSIS_DIR / args.run / "journal_metrics_long.csv")
    try:
        long_rows = load_long(long_csv)
    except FileNotFoundError as exc:
        print(f"[journal_plots] {exc}; skipping fig_tracking and fig_effort.")
        long_rows = []

    wrote_any = False
    if long_rows:
        wrote_any |= fig_tracking(long_rows, args.controllers,
                                  out_dir / "fig_tracking", thesis=args.thesis)
        wrote_any |= fig_effort(long_rows, args.controllers,
                                out_dir / "fig_effort", thesis=args.thesis)
        wrote_any |= fig_random_disturbance(long_rows, args.controllers,
                                            out_dir / "fig_random_disturbance",
                                            thesis=args.thesis)

    tiers = _parse_tiers(args.impulses)
    wrote_any |= fig_recovery_traces(args.run, args.controllers, args.direction,
                                     tiers, out_dir / "fig_recovery_traces",
                                     thesis=args.thesis)

    if not wrote_any:
        print("[journal_plots] nothing written -- no usable data for any figure.")
        return 1
    print("[journal_plots] done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
