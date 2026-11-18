#!/usr/bin/env python3
"""
expB_plots.py — Experiment B figures: nominal cost of each learned channel.

Reads the per-variant `journal_metrics_long.csv` written by `run.py analyse`
and renders paper figures through core/pubstyle.py.

Form: six named categories with one reference arm. Identity comes from the
category LABEL and its position, not from hue, so the chart uses one accent
plus a neutral for the reference rather than six cycled colours — there is no
categorical palette to CVD-validate, and no colour-by-rank.

The speed panel is not decoration. The policy was trained at 0.8 m/s and these
cells command 0.7, so the unablated arm undershoots; variants that walk faster
get a lower cost of transport almost mechanically, because CoT divides energy
by distance travelled. Showing cost without speed beside it would invite
exactly the wrong reading.

Usage:
    python3 expB_plots.py --prefix 20260915-000548_expB_nominal_0p7 \
        --outdir ../../icra2027-paper/figures
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from .core import pubstyle as PS
else:
    from core import pubstyle as PS

if __package__:
    from .core import results as R
else:
    from core import results as R

ANALYSIS = R.ANALYSIS_DIR

REFERENCE = "full"
# Fixed presentation order: reference first, then channels from the top of the
# hierarchy (body command) down to the gait clock. Never reordered by value —
# rank-ordering bars would make the reader compare against a moving baseline.
ORDER = ["full", "no_velocity", "no_grf", "no_footsteps", "no_height", "no_gait"]
PRETTY = {
    "full": "unablated",
    "no_velocity": "no body-vel.",
    "no_grf": "no stance GRF",
    "no_footsteps": "no footstep",
    "no_height": "no height",
    "no_gait": "no cadence",
}
ACCENT = PS.CONTROLLER_STYLE["ours"][1]       # the proposed controller's hue
NEUTRAL = "#8a8f98"                       # reference arm — deliberately muted


def load(prefix: str) -> dict:
    """{variant: {metric: (mean, lo, hi, n)}}"""
    out = {}
    for d in sorted(ANALYSIS.glob(f"{prefix}_*")):
        variant = d.name[len(prefix) + 1:]
        f = d / "journal_metrics_long.csv"
        if not f.is_file():
            continue
        rows = {}
        for r in csv.DictReader(f.open()):
            try:
                rows[r["metric"]] = (float(r["mean"]), float(r["ci95_lo"]),
                                     float(r["ci95_hi"]), int(r["n"]))
            except (TypeError, ValueError):
                continue
        if rows:
            out[variant] = rows
    return out


def _panel(ax, data, metric, xlabel, ref_line=None, ref_label=None):
    variants = [v for v in ORDER if v in data and metric in data[v]]
    ys = range(len(variants))
    means = [data[v][metric][0] for v in variants]
    lo = [data[v][metric][0] - data[v][metric][1] for v in variants]
    hi = [data[v][metric][2] - data[v][metric][0] for v in variants]
    colors = [NEUTRAL if v == REFERENCE else ACCENT for v in variants]
    ax.barh(list(ys), means, xerr=[lo, hi], color=colors, height=0.62,
            error_kw={"elinewidth": 0.9, "capsize": 2.0, "ecolor": "#3c4048"})
    ax.set_yticks(list(ys))
    ax.set_yticklabels([PRETTY.get(v, v) for v in variants])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    # Reference guide: the unablated value, so every bar is read against it.
    if REFERENCE in data and metric in data[REFERENCE]:
        ax.axvline(data[REFERENCE][metric][0], color=NEUTRAL, lw=0.9,
                   ls=(0, (4, 2)), zorder=0)
    if ref_line is not None:
        ax.axvline(ref_line, color="#3c4048", lw=0.9, ls=(0, (1, 2)), zorder=0)
        ax.annotate(ref_label, xy=(ref_line, -0.62), xycoords=("data", "data"),
                    ha="center", va="bottom", fontsize=PS.BASE_FONT_PT - 2,
                    color="#3c4048")
    ax.grid(axis="x", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)


def _dots(ax, data, metric, xlabel, ref_line=None, ref_label=None):
    """Position-encoded panel for a quantity whose interesting range is narrow.

    A bar would have to start at zero (truncating a bar baseline is a
    misreading trap), which compresses a 0.64-0.80 m/s spread into the last
    fifth of the axis. A dot encodes position, not length, so the axis may be
    clipped to the data without misleading anyone.
    """
    variants = [v for v in ORDER if v in data and metric in data[v]]
    ys = list(range(len(variants)))
    means = [data[v][metric][0] for v in variants]
    lo = [data[v][metric][0] - data[v][metric][1] for v in variants]
    hi = [data[v][metric][2] - data[v][metric][0] for v in variants]
    colors = [NEUTRAL if v == REFERENCE else ACCENT for v in variants]
    ax.errorbar(means, ys, xerr=[lo, hi], fmt="none",
                ecolor="#3c4048", elinewidth=0.9, capsize=2.0, zorder=2)
    ax.scatter(means, ys, s=42, c=colors, zorder=3,
               edgecolors=PS.SURFACE, linewidths=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([PRETTY.get(v, v) for v in variants])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    if REFERENCE in data and metric in data[REFERENCE]:
        ax.axvline(data[REFERENCE][metric][0], color=NEUTRAL, lw=0.9,
                   ls=(0, (4, 2)), zorder=0)
    if ref_line is not None:
        ax.axvline(ref_line, color="#3c4048", lw=0.9, ls=(0, (1, 2)), zorder=0)
    span = max(means + [ref_line or means[0]]) - min(means + [ref_line or means[0]])
    pad = max(span * 0.28, 0.02)
    ax.set_xlim(min(means + [ref_line or means[0]]) - pad,
                max(means + [ref_line or means[0]]) + pad)
    ax.set_ylim(len(variants) - 0.4, -0.9)
    if ref_line is not None:
        ax.annotate(ref_label, xy=(ref_line, -0.8), ha="center", va="bottom",
                    fontsize=PS.BASE_FONT_PT - 2.5, color="#3c4048")
    if REFERENCE in data and metric in data[REFERENCE]:
        ax.annotate("unablated", xy=(data[REFERENCE][metric][0], -0.8),
                    ha="center", va="bottom",
                    fontsize=PS.BASE_FONT_PT - 2.5, color=NEUTRAL)
    ax.grid(axis="x", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)


def fig_cost(data, outdir: Path, commanded: float):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    _panel(axes[0], data, "mechanical_cot_abs", "mechanical CoT")
    _dots(axes[1], data, "mean_vx", "achieved speed (m/s)",
          ref_line=commanded, ref_label=f"commanded {commanded:g}")
    axes[1].set_yticklabels([])
    fig.tight_layout(w_pad=1.0)
    PS.savefig(fig, outdir / "fig_expB_cost")


def fig_effort(data, outdir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    _panel(axes[0], data, "torque_rms_Nm", r"torque RMS (N$\cdot$m)")
    _panel(axes[1], data, "torque_rate_rms_Nm_s", r"torque rate (N$\cdot$m/s)")
    _panel(axes[2], data, "mech_power_abs_mean_W", "mech. power (W)")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout(w_pad=1.0)
    PS.savefig(fig, outdir / "fig_expB_effort")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--commanded", type=float, default=0.7)
    args = ap.parse_args()

    PS.apply_style()
    data = load(args.prefix)
    if not data:
        raise SystemExit(f"no analysed cells for prefix {args.prefix!r}")
    missing = [v for v in ORDER if v not in data]
    if missing:
        print(f"[warn] not analysed, omitted from figures: {missing}")
    print(f"[expB] variants: {[v for v in ORDER if v in data]}")
    outdir = Path(args.outdir)
    fig_cost(data, outdir, args.commanded)
    fig_effort(data, outdir)


if __name__ == "__main__":
    main()
