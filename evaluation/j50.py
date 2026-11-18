#!/usr/bin/env python3
"""
j50.py — Dose-response analysis of a directional impulse sweep.

Per (controller, direction) it fits a logistic survival curve to every run in the
ladder and reports J50: the impulse at which survival probability crosses 50%.
Uncertainty comes from a stratified bootstrap that resamples runs within each
impulse rung, which preserves the sweep's design (equal runs per rung).

Why not read J50 off the ladder directly: interpolating between the two rungs
that happen to straddle 8/16 uses 2 of 11 rungs and swings with the noise in
those two cells. The fit uses all of them.

What the intervals do and do not cover: they describe sampling over the two
things that vary between runs of a cell -- gait phase at push and commanded
speed -- on one robot model, one terrain and one training seed per policy. They
are not uncertainty about another robot, another seed, or hardware.

Outputs (into $ULA_EVAL_ANALYSIS, defaulting to data/evaluation/analysis):
  j50_table.csv / j50_table.tex   the numbers
  fig_survival_curves.{pdf,png}   fitted curves per direction
  fig_j50.{pdf,png}               J50 with confidence intervals
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

if __package__:
    from .core import pubstyle as S
    from .core import results as R
else:
    from core import pubstyle as S
    from core import results as R

RESULTS_DIR = R.RESULTS_DIR
ANALYSIS_DIR = R.ANALYSIS_DIR

DIRS = ["fwd", "back", "left", "right", "up", "down"]
DIR_LABEL = {"fwd": "Forward (+X)", "back": "Backward (-X)",
             "left": "Left (+Y)", "right": "Right (-Y)",
             "up": "Up (+Z)", "down": "Down (-Z)"}

# Colors/markers/dashes come from core/pubstyle.py (single source of truth,
# shared with plot.py). Slots 1-3 (B, X, Y) are all-pairs CVD-validated; the
# aqua slot sits below 3:1 against the surface, so every series also carries
# a distinct marker and dash pattern: identity survives greyscale printing
# and colour-vision deficiency without relying on hue alone.
# The paper's three arms, in table order. Retired series (rl_X, rl_Y, rl_Z,
# rl_Z2, rl_Beta*, rl_Gamma1) are deliberately absent: their checkpoints cannot
# be evaluated on this build, so plotting them would mix live measurements with
# historical record. pubstyle still carries their styles for re-rendering an
# old figure on purpose.
SERIES_SPEC = [("wbic", "kim"), ("rl_rudin", "rudin"), ("rl_ours", "ours")]


def build_series(thesis: bool = False):
    """[(tag, label, color, marker, dash), ...]; thesis=True swaps in the
    msc-thesis Baseline/Proposed wording for B/X (see pubstyle.controller_style)."""
    return [(tag, *S.controller_style(key, thesis=thesis)) for tag, key in SERIES_SPEC]


SERIES = build_series()

INK = S.INK
INK_MUTED = S.INK_MUTED
GRID = S.GRID


# --- data ----------------------------------------------------------------

def load_runs(test: str, series=SERIES) -> dict:
    """{(tag, direction): {impulse: [0/1, ...]}} from a sweep's summary.csv files."""
    out: dict = defaultdict(lambda: defaultdict(list))
    for tag, _, _, _, _ in series:
        for path in sorted((RESULTS_DIR / test / tag).glob("*/summary.csv")):
            m = re.match(r"([a-z]+)_(\d+)Ns$", path.parent.name)
            if not m:
                continue                      # noforce and non-integer cells
            direction, impulse = m.group(1), float(m.group(2))
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        out[(tag, direction)][impulse].append(
                            int(float(row["survived"])))
                    except (KeyError, TypeError, ValueError):
                        continue
    return out


# --- logistic fit --------------------------------------------------------

def fit_logistic(rungs, iters: int = 200):
    """Firth-penalised fit of P(survive) = sigmoid(a + b*J).

    `rungs` is [(impulse, successes, trials)] -- the ladder is a designed
    experiment with many runs at each of a few magnitudes, so aggregating is
    exact and far cheaper than iterating over individual runs.

    Plain maximum likelihood is unusable here. Several cells go straight from
    16/16 to 0/16 with no partial rung between them (complete separation), and
    the MLE for that data is an infinitely steep step: the slope runs away, the
    intercept follows it, and a bootstrap collapses to a zero-width interval
    that looks like certainty but is an artefact of the likelihood having no
    maximum. Firth's penalty (Heinze & Schemper 2002) adds the Jeffreys prior
    -- equivalently a half-observation of each outcome, weighted by leverage --
    which keeps the estimate finite and the curvature meaningful under
    separation while vanishing as the data become informative.
    """
    a, b = 4.0, -0.2
    for _ in range(iters):
        g0 = g1 = h00 = h01 = h11 = 0.0
        cache = []
        for impulse, k, n in rungs:
            z = max(-30.0, min(30.0, a + b * impulse))
            p = 1.0 / (1.0 + math.exp(-z))
            w = p * (1.0 - p)
            g0 += k - n * p
            g1 += (k - n * p) * impulse
            h00 += n * w
            h01 += n * w * impulse
            h11 += n * w * impulse * impulse
            cache.append((impulse, n, p, w))
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-14:
            break
        # Firth score correction: + sum_i h_ii * (1/2 - p_i) * x_i, with h_ii
        # the leverage of observation i under the current fit.
        for impulse, n, p, w in cache:
            lev = w * (h11 - 2.0 * h01 * impulse + h00 * impulse * impulse) / det
            adj = lev * (0.5 - p)
            g0 += n * adj
            g1 += n * adj * impulse
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        # Damp the step: under near-separation an undamped Newton step can
        # overshoot into the flat tail and stall there.
        scale = min(1.0, 4.0 / (abs(da) + abs(db) + 1e-12))
        a += da * scale
        b += db * scale
        if abs(da) + abs(db) < 1e-10:
            break
    return a, b


def as_rungs(by_impulse: dict):
    return [(j, sum(ys), len(ys)) for j, ys in sorted(by_impulse.items())]


def informative_rungs(by_impulse: dict) -> int:
    """Rungs whose survival fraction is strictly between 0 and 1.

    Two of these are the minimum that can pin down both where the curve
    crosses 50% and how steep it is. With fewer, the ladder brackets the
    threshold but cannot locate it, and any point estimate is really an
    artefact of the gap between rungs.
    """
    return sum(1 for _, ys in by_impulse.items() if 0 < sum(ys) < len(ys))


def bracket(by_impulse: dict):
    """(last impulse with survival >= 50%, first with < 50%)."""
    lo = hi = None
    for j, ys in sorted(by_impulse.items()):
        p = sum(ys) / len(ys)
        if p >= 0.5:
            lo = j
        elif hi is None:
            hi = j
    return lo, hi


def j50_of(a: float, b: float):
    return -a / b if b < 0 else None


def bootstrap_j50(by_impulse: dict, draws: int, rng, j_max: float):
    """Stratified bootstrap: resample runs within each impulse rung.

    Resampling the runs of a rung with replacement is exactly a binomial draw
    at the rung's observed rate, so the successes are drawn directly.
    """
    rungs = as_rungs(by_impulse)
    vals = []
    for _ in range(draws):
        sample = [(j, int(rng.binomial(n, k / n)), n) for j, k, n in rungs]
        a, b = fit_logistic(sample)
        j = j50_of(a, b)
        # Discard draws whose crossing falls outside the tested ladder: the
        # data cannot locate a threshold there, and keeping them would invent a
        # precise-looking interval out of extrapolation.
        if j is not None and 0.0 < j <= j_max * 1.5:
            vals.append(j)
    vals.sort()
    if len(vals) < draws * 0.5:
        return None, None
    return (vals[int(0.025 * len(vals))], vals[min(len(vals) - 1,
                                                   int(0.975 * len(vals)))])


def analyse(runs: dict, draws: int, seed: int, series=SERIES):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = []
    for tag, label, *_ in series:
        for direction in DIRS:
            by_impulse = runs.get((tag, direction))
            if not by_impulse:
                continue
            j_max = max(by_impulse)
            rung_counts = [len(ys) for ys in by_impulse.values()]
            n_runs = sum(rung_counts)
            a, b = fit_logistic(as_rungs(by_impulse))
            j50 = j50_of(a, b)
            n_inf = informative_rungs(by_impulse)
            lo, hi = (None, None)
            # Below the ladder: survival under 50% at EVERY rung. Decided from
            # the rates, not the fit -- an all-zero ladder can leave the slope
            # non-negative, which the fit would otherwise read as "never
            # crosses", i.e. censored ABOVE the ladder: the opposite of the data.
            below = all(sum(ys) / len(ys) < 0.5 for ys in by_impulse.values())
            censored = (not below) and (j50 is None or j50 > j_max)
            # Three outcomes, in decreasing order of what the data support:
            #   censored   never drops below 50% inside the ladder
            #   unresolved crosses, but fewer than two partial rungs pin it
            #   resolved   point estimate with a bootstrap interval
            unresolved = (not censored) and (below or n_inf < 2)
            if not censored and not unresolved:
                lo, hi = bootstrap_j50(by_impulse, draws, rng, j_max)
            br = bracket(by_impulse) if unresolved else (None, None)
            rows.append({
                "controller": tag, "label": label, "direction": direction,
                "n_runs": n_runs, "j_max": j_max,
                "runs_per_rung": max(set(rung_counts), key=rung_counts.count),
                "j50": j50, "ci_lo": lo, "ci_hi": hi,
                "slope": b, "censored": censored, "unresolved": unresolved,
                "bracket": br, "informative_rungs": n_inf,
                "survival": {j: sum(ys) / len(ys)
                             for j, ys in sorted(by_impulse.items())},
                "coef": (a, b),
            })
    return rows


def paired_delta(runs: dict, tag: str, dirs, draws: int, seed: int):
    """Bootstrap CI for mean J50 difference against WBIC over `dirs`."""
    import numpy as np
    rng = np.random.default_rng(seed)

    def resample(d):
        return [(j, int(rng.binomial(n, k / n)), n) for j, k, n in as_rungs(d)]

    diffs = []
    for _ in range(draws):
        per_dir = []
        for direction in dirs:
            base = runs.get(("wbic", direction))
            other = runs.get((tag, direction))
            if not base or not other:
                continue
            base_max, other_max = max(base) * 1.5, max(other) * 1.5
            jb = j50_of(*fit_logistic(resample(base)))
            jo = j50_of(*fit_logistic(resample(other)))
            # Same out-of-ladder guard as bootstrap_j50: a resample of a
            # degenerate rung (e.g. 100% survival at every tested magnitude)
            # can fit a near-zero slope whose J50 explodes to an absurd value
            # and dominates the mean, so discard draws outside each series'
            # own tested range rather than trusting the raw a/b crossing.
            if jb is None or not (0.0 < jb <= base_max):
                continue
            if jo is None or not (0.0 < jo <= other_max):
                continue
            per_dir.append(jo - jb)
        if per_dir:
            diffs.append(sum(per_dir) / len(per_dir))
    if not diffs:
        return None
    diffs.sort()
    return (sum(diffs) / len(diffs),
            diffs[int(0.025 * len(diffs))],
            diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))])


# --- output --------------------------------------------------------------

def bracket_text(br) -> str:
    """'(lo, hi]' for a bracketed crossing; '<hi' when even the lowest rung
    is below 50% (the threshold lies under the ladder)."""
    lo, hi = br
    return f"<{hi:.0f}" if lo is None else f"({lo:.0f}, {hi:.0f}]"


def fmt(row) -> str:
    if row["censored"]:
        return f">{row['j_max']:.0f}"
    if row["unresolved"]:
        if row["bracket"][0] is None:
            return f"{bracket_text(row['bracket'])} below ladder"
        return f"{bracket_text(row['bracket'])} unresolved"
    if row["ci_lo"] is None:
        return f"{row['j50']:.1f}"
    return f"{row['j50']:.1f} [{row['ci_lo']:.1f}, {row['ci_hi']:.1f}]"


def write_tables(rows, deltas, out_dir: Path = ANALYSIS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "j50_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "direction", "n_runs", "J50_Ns",
                    "ci_lo_Ns", "ci_hi_Ns", "slope", "censored_above_Ns",
                    "informative_rungs", "unresolved_bracket_Ns"])
        for r in rows:
            w.writerow([r["controller"], r["direction"], r["n_runs"],
                        # 4dp, not 2: this CSV is re-rounded downstream
                        # (master_j50.py renders 1dp), and rounding twice moved
                        # up's 40.8499 to 40.9 against the 40.8 printed here.
                        "" if (r["censored"] or r["unresolved"]) else f"{r['j50']:.4f}",
                        "" if r["ci_lo"] is None else f"{r['ci_lo']:.4f}",
                        "" if r["ci_hi"] is None else f"{r['ci_hi']:.4f}",
                        f"{r['slope']:.4f}",
                        f"{r['j_max']:.0f}" if r["censored"] else "",
                        r["informative_rungs"],
                        "" if not r["unresolved"] else
                        bracket_text(r["bracket"]).replace(" ", "")])

    tex = [r"\begin{tabular}{llr}", r"\toprule",
           r"Controller & Direction & $J_{50}$ (N\,s), 95\% CI \\", r"\midrule"]
    for r in rows:
        tex.append(f"{r['label']} & {DIR_LABEL[r['direction']]} & "
                   f"{fmt(r).replace('>', r'$>$')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "j50_table.tex").write_text("\n".join(tex) + "\n")
    return csv_path


def make_figures(rows, test: str, series=SERIES, out_dir: Path = ANALYSIS_DIR,
                 width_scale: float = 1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    S.apply_style()
    by_key = {(r["controller"], r["direction"]): r for r in rows}
    # Legends are built from `series`, but a run only ever has data for
    # whichever controllers were actually swept (e.g. just B/X in the
    # thesis's 2-way comparison) -- without this filter every legend would
    # carry phantom entries (marker + label, no line) for the paper's other
    # ablation slots (Y/Z/Z2) that this run never touched.
    present = {r["controller"] for r in rows}
    series = [s for s in series if s[0] in present]

    # --- Figure 1: fitted survival curves, one panel per direction ---------
    # Height is NOT scaled by width_scale, unlike width: every label in this
    # figure is a fixed point size (never scaled down for the thesis, so it
    # reads at the same physical size as thesis body text -- see
    # pubstyle.FIG_WIDTH_THESIS_IN). Shrinking height in lockstep with width
    # left too little room between the two rows' independent y-axis labels
    # ("Survival probability" x2) and they visibly collided/touched at
    # width_scale < 1. Width still shrinks to fit the thesis text width;
    # height stays fixed so fixed-size labels keep their clearance.
    fig, axes = plt.subplots(2, 3, figsize=(10.5 * width_scale, 6.0),
                             sharex=True, sharey=True)
    for ax, direction in zip(axes.ravel(), DIRS):
        ax.set_facecolor("white")
        ax.axhline(0.5, color=GRID, lw=1.0, zorder=1)
        for tag, label, colour, marker, dash in series:
            r = by_key.get((tag, direction))
            if not r:
                continue
            a, b = r["coef"]
            xs = np.linspace(0, r["j_max"] * 1.05, 200)
            ys = 1.0 / (1.0 + np.exp(-np.clip(a + b * xs, -30, 30)))
            ax.plot(xs, ys, color=colour, lw=2.0, ls=dash, zorder=3)
            jx = sorted(r["survival"])
            ax.plot(jx, [r["survival"][j] for j in jx], marker, color=colour,
                    ms=5.5, mew=1.2, mec="white", ls="none", zorder=4)
            if not r["censored"] and not r["unresolved"]:
                ax.plot([r["j50"]], [0.5], marker="|", color=colour,
                        ms=11, mew=2.2, zorder=5)
        ax.set_title(DIR_LABEL[direction], fontsize=10, color=INK, pad=6)
        ax.set_ylim(-0.04, 1.04)
        ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=INK_MUTED, labelsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Impulse J  (N·s)", fontsize=10, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Survival probability", fontsize=10, color=INK)
    handles = [plt.Line2D([], [], color=c, lw=2.0, ls=d, marker=m, ms=5.5,
                          mec="white", mew=1.2, label=lab)
               for _, lab, c, m, d in series]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, -0.005))
    per_rung = {r["runs_per_rung"] for r in rows}
    n_txt = (str(next(iter(per_rung))) if len(per_rung) == 1
             else f"{min(per_rung)}–{max(per_rung)}")
    fig.suptitle("Push-recovery survival vs impulse  "
                 f"(tick marks: $J_{{50}}$; {n_txt} runs per point)",
                 fontsize=11.5, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    S.savefig(fig, out_dir / "fig_survival_curves")

    # --- Figure 2: J50 with confidence intervals ---------------------------
    fig_height = 3.5 if width_scale < 1 else 5.0
    fig, ax = plt.subplots(figsize=(8.2 * width_scale, fig_height))
    ax.set_facecolor("white")
    j_max = max(r["j_max"] for r in rows)
    ypos, ylabels = [], []
    y = 0.0
    for direction in DIRS:
        group_start = len(ylabels)
        for tag, label, colour, marker, _ in series:
            r = by_key.get((tag, direction))
            if not r:
                continue
            if r["censored"]:
                ax.annotate("", xy=(j_max * 1.10, y), xytext=(j_max * 0.99, y),
                            arrowprops=dict(arrowstyle="-|>", color=colour,
                                            lw=2.0))
                ax.text(j_max * 1.13, y, f">{r['j_max']:.0f}", va="center",
                        fontsize=11, color=INK_MUTED)
            elif r["unresolved"]:
                # The ladder brackets the threshold but cannot locate it, so
                # show the bracket as an open span -- never a point, which
                # would imply a precision the rungs do not support.
                lo_b, hi_b = r["bracket"]
                if lo_b is None:
                    # Threshold below the lowest rung: arrow pointing down-scale.
                    ax.annotate("", xy=(hi_b * 0.85, y), xytext=(hi_b * 1.01, y),
                                arrowprops=dict(arrowstyle="-|>", color=colour,
                                                lw=2.0))
                    ax.text(hi_b * 0.82, y, f"<{hi_b:.0f}", va="center",
                            ha="right", fontsize=11, color=INK_MUTED)
                else:
                    ax.plot([lo_b, hi_b], [y, y], color=colour, lw=2.0, ls=":",
                            solid_capstyle="butt", zorder=3)
                    for xb in (lo_b, hi_b):
                        ax.plot([xb], [y], marker="|", color=colour, ms=9,
                                mew=2.0, zorder=4)
                    ax.text((lo_b + hi_b) / 2.0, y + 0.30,
                            f"({lo_b:.0f}, {hi_b:.0f}]", ha="center",
                            fontsize=11, color=INK_MUTED, style="italic")
            else:
                if r["ci_lo"] is not None:
                    ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=colour,
                            lw=2.0, solid_capstyle="round", zorder=3)
                ax.plot([r["j50"]], [y], marker, color=colour, ms=7,
                        mec="white", mew=1.2, zorder=4)
                ax.text(r["j50"], y + 0.30, f"{r['j50']:.1f}", ha="center",
                        fontsize=11, color=INK_MUTED)
            ypos.append(y)
            ylabels.append("")
            y -= 1.0
        group_len = len(ylabels) - group_start
        if group_len == 0:
            continue                          # no series for this direction
        ylabels[group_start + group_len // 2] = DIR_LABEL[direction]
        y -= 0.7
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=11, color=INK)
    ax.set_xlabel("$J_{50}$ — impulse at 50% survival  (N·s)", fontsize=11,
                  color=INK)
    ax.set_xlim(0, j_max * 1.22)
    ax.grid(True, axis="x", color=GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=11)
    handles = [plt.Line2D([], [], color=c, lw=2.0, marker=m, ms=7,
                          mec="white", mew=1.2, ls="none", label=lab)
               for _, lab, c, m, _ in series]
    if any(r["censored"] or r["unresolved"] for r in rows):
        handles.append(plt.Line2D([], [], color=INK_MUTED, lw=2.0, ls=":",
                                  label="threshold bracketed, not resolved"))
    # Outside the axes: in-axes placement collided with the bottom rows, and
    # the empty left half is not reliably empty for another sweep's data.
    fig.legend(handles=handles, loc="lower center", ncol=2 if width_scale < 1 else 4,
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.005))
    ax.set_title("Impulse tolerance by push direction  "
                 "(bars: 95% bootstrap CI; arrows: no crossing in range)",
                 fontsize=11, color=INK, pad=10)
    fig.tight_layout(rect=(0, 0.20 if width_scale < 1 else 0.05, 1, 1))
    S.savefig(fig, out_dir / "fig_j50")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="full_3way", help="results run folder")
    ap.add_argument("--draws", type=int, default=1000,
                    help="bootstrap resamples per estimate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--thesis", action="store_true",
                    help="msc-thesis wording (Baseline/Proposed) and figure "
                         "width matched to the thesis's ~5.9in text width. "
                         "Written to $ULA_EVAL_ANALYSIS/thesis/ (default "
                         "data/evaluation/analysis/thesis; these tables/figures "
                         "are not run-scoped even in paper mode -- see README).")
    args = ap.parse_args(argv)
    series = build_series(args.thesis)
    out_dir = (ANALYSIS_DIR / "thesis") if args.thesis else ANALYSIS_DIR
    width_scale = (S.FIG_WIDTH_THESIS_IN / 10.5) if args.thesis else 1.0

    runs = load_runs(args.run, series)
    if not runs:
        raise SystemExit(f"no summary.csv found under results/{args.run}")
    rows = analyse(runs, args.draws, args.seed, series)

    lateral = ["left", "right"]
    deltas = {tag: paired_delta(runs, tag, lateral, args.draws, args.seed + 1)
              for tag, *_ in series if tag != "wbic"}

    print(f"{'controller':>6} {'direction':>6} {'n':>5}  "
          f"{'J50 (N·s), 95% CI':<24} slope")
    for r in rows:
        print(f"{r['controller']:>6} {r['direction']:>6} {r['n_runs']:5d}  "
              f"{fmt(r):<24} {r['slope']:+.3f}")
    print("\nmean J50 difference vs WBIC, lateral (left+right):")
    for tag, d in deltas.items():
        if d:
            print(f"  {tag}: {d[0]:+.1f} N·s   95% CI [{d[1]:+.1f}, {d[2]:+.1f}]")

    csv_path = write_tables(rows, deltas, out_dir)
    print(f"\n-> {csv_path}")
    print(f"-> {out_dir / 'j50_table.tex'}")
    if not args.no_figures:
        make_figures(rows, args.run, series, out_dir, width_scale)
        print(f"-> {out_dir / 'fig_survival_curves.pdf'}")
        print(f"-> {out_dir / 'fig_j50.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
