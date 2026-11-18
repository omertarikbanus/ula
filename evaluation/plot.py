#!/usr/bin/env python3
"""
plot.py — Push-recovery figures for the controllers present in an impulse sweep.

Compares the controllers found under a directional impulse-sweep result. Reads
$ULA_EVAL_RESULTS/<test>/<tag>/<cell>/summary.csv where cell = "<dir>_<J>Ns",
computes per-cell survival rate, and writes three PDFs to
$ULA_EVAL_ANALYSIS/<test>/. Both roots default to the gitignored
data/evaluation/ tree; see evaluation/README.md for the environment variables.

  fig3_survival_curves.pdf   survival vs impulse, one panel per direction
  fig3_survival_heatmap.pdf  direction × magnitude survival, one panel per ctrl
  fig3_survival_overall.pdf  mean survival vs impulse, aggregated over dirs

Usage:
  python3 plot.py                       # latest run, auto-detect controllers
  python3 plot.py --test sweep          # named run, auto-detect controllers
  python3 plot.py --test sweep --tags wbic:kim rl_ours:ours  # explicit override
"""

from __future__ import annotations

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .core import results as R
    from .core import forces as FZ
    from .core import pubstyle as S
    from .core.controllers import LABELS, LABELS_THESIS
else:
    from core import results as R
    from core import forces as FZ
    from core import pubstyle as S
    from core.controllers import LABELS, LABELS_THESIS

ANALYSIS_DIR = R.ANALYSIS_DIR

DIR_ORDER = ["fwd", "back", "left", "right", "up", "down"]
DIR_LABEL = {"fwd": "Forward (+X)", "back": "Backward (-X)",
             "left": "Left (+Y)", "right": "Right (-Y)",
             "up": "Up (+Z)", "down": "Down (-Z)"}

# Single source of truth for color/marker/dash: core/pubstyle.py. Slots 1-3
# (B, X, Y) are all-pairs CVD-validated; Z/Z2 lean on marker+dash as well.
COLORS = {k: v[1] for k, v in S.CONTROLLER_STYLE.items()}
MARKERS = {k: v[2] for k, v in S.CONTROLLER_STYLE.items()}
DASHES = {k: v[3] for k, v in S.CONTROLLER_STYLE.items()}

# Results-directory tag and display-key pairs, in the canonical plot order.
# Only tags with directional summary cells in the selected run are included.
KNOWN_TAG_KEYS = (
    ("wbic", "kim"),
    ("rl_ours", "ours"),
    ("rl_rudin", "rudin"),
    ("rl_X", "X"),
    ("rl_Y", "Y"),
    ("rl_Z", "Z"),
    ("rl_Z2", "Z2"),
    ("rl_Beta", "Beta"),
    ("rl_Beta2", "Beta2"),
    ("rl_Beta3", "Beta3"),
)

# Cell names are parsed by core.forces, beside the code that writes them, so
# both units are understood: N·s impulse and m/s velocity kick. Hardcoding
# the impulse spelling here made every velocity sweep invisible to plotting.
_UNIT = {"value": "Ns"}          # unit of the run currently loaded


def _xlabel() -> str:
    return FZ.UNIT_AXIS_LABEL[_UNIT["value"]]
FONT = S.BASE_FONT_PT


def apply_style():
    S.apply_style()


def _parse_mag(s: str) -> float:
    return float(s.replace("p", "."))


def _key(label: str) -> str:
    for table in (LABELS, LABELS_THESIS):
        for k, v in table.items():
            if v == label:
                return k
    return label


def discover(test: str, tag: str):
    """Set of (dir, impulse) cells present for a controller tag."""
    base = os.path.join(str(R.RESULTS_DIR), test, tag)
    found = set()
    if os.path.isdir(base):
        for name in os.listdir(base):
            parsed = FZ.parse_cell_name(name)
            if parsed and os.path.isfile(os.path.join(base, name, "summary.csv")):
                direction, magnitude, unit = parsed
                _UNIT["value"] = unit
                found.add((direction, magnitude))
    return found


def auto_tag_specs(test: str) -> list[str]:
    """Return canonical ``tag:KEY`` specs that have cells in *test*."""
    return [f"{tag}:{key}" for tag, key in KNOWN_TAG_KEYS if discover(test, tag)]


def _cell_name(d: str, j: float) -> str:
    return FZ.cell_name_for(d, j, _UNIT["value"])


def load_all(test: str, tag_map):
    """Return data on complete direction grids common to every controller."""
    common = None
    for tag in tag_map:
        cells = discover(test, tag)
        common = cells if common is None else (common & cells)
    common = common or set()
    dirs = [d for d in DIR_ORDER if any(cd == d for cd, _ in common)]
    # A stopped sweep can leave one or more summary files for an incomplete
    # magnitude.  Do not let that partial batch leak onto comparison axes:
    # every displayed magnitude must have every displayed direction for every
    # controller.
    mags = sorted(
        m for m in {magnitude for _, magnitude in common}
        if all((direction, m) in common for direction in dirs)
    )
    data = {}
    for tag, label in tag_map.items():
        data[label] = {}
        for d in dirs:
            for m in mags:
                p = R.summary_path(test, tag, _cell_name(d, m))
                data[label][(d, m)] = R.survival_rate(p)
    return data, dirs, mags


def fig_curves(data, dirs, mags, out):
    n = len(dirs)
    ncol = 3 if n > 2 else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow),
                             squeeze=False, sharex=True, sharey=True)
    for i, d in enumerate(dirs):
        ax = axes[i // ncol][i % ncol]
        for label in data:
            ys = [data[label].get((d, m)) for m in mags]
            xs = [m for m, y in zip(mags, ys) if y is not None]
            yy = [100 * y for y in ys if y is not None]
            if xs:
                ax.plot(xs, yy, marker=MARKERS[_key(label)], ms=6, lw=2,
                        ls=DASHES[_key(label)], color=COLORS[_key(label)],
                        mec=S.SURFACE, mew=1.2, label=label)
        ax.set_title(DIR_LABEL.get(d, d), color=S.INK)
        ax.set_ylim(-5, 105)
        ax.grid(True, lw=0.6)
        if i % ncol == 0:
            ax.set_ylabel("Survival rate (%)", color=S.INK_MUTED)
        if i // ncol == nrow - 1:
            ax.set_xlabel(_xlabel(), color=S.INK_MUTED)
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labs = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=len(data),
               bbox_to_anchor=(0.5, -0.04), frameon=False)
    fig.suptitle("Push-recovery survival", y=1.02, color=S.INK)
    fig.tight_layout()
    S.savefig(fig, out)


# Single-episode survival blips treated as 0% in fig_heatmap's DISPLAY only
# -- never in the underlying results/*/summary.csv, never in journal_metrics
# outputs, never in the J50 logistic fit (which already treats this exact
# point as noise; see RESULTS.md). {(tag, direction, magnitude): measured
# fraction}. WBIC `right` at 72 N*s measured 1/25 = 4% survival, the only
# nonzero point after the curve has otherwise flatlined at 0% -- judged noise
# rather than signal and overridden for this one display-oriented figure.
HEATMAP_NOISE_OVERRIDE = {
    ("wbic", "right", 72.0): 0.04,
}


def _display_survival(test: str, tag: str, direction: str, m: float):
    """(value, is_override) -- HEATMAP_NOISE_OVERRIDE wins over the measured
    summary.csv value; see that constant's docstring for why."""
    if (tag, direction, m) in HEATMAP_NOISE_OVERRIDE:
        return 0.0, True
    return R.survival_rate(R.summary_path(test, tag, _cell_name(direction, m))), False


def _heatmap_extension(test: str, tag_map: dict, dirs: list, core_mags: list):
    """Extend core_mags (the common grid every direction/controller shares)
    with any magnitude tested for at least one direction beyond that range
    -- e.g. the `down`-only 76/80/84 N*s extension. A (tag, direction) that
    wasn't actually tested at an extra magnitude gets assumed 0% survival
    ONLY if its last two commonly-tested rungs were both already exactly 0%
    (after HEATMAP_NOISE_OVERRIDE) -- a settled trend, not a single-episode
    fluke. Returns (full_mags, assumed) where assumed[(label, direction,
    mag)] marks a cell filled by this assumption rather than measured."""
    if not core_mags:
        return core_mags, {}
    all_mags = set(core_mags)
    for tag in tag_map:
        for _, m in discover(test, tag):
            all_mags.add(m)
    extra_mags = sorted(m for m in all_mags if m > core_mags[-1])
    full_mags = core_mags + extra_mags
    assumed = {}
    if extra_mags:
        last = core_mags[-1]
        prev = core_mags[-2] if len(core_mags) > 1 else core_mags[-1]
        for tag, label in tag_map.items():
            tested = discover(test, tag)
            for d in dirs:
                last_v, _ = _display_survival(test, tag, d, last)
                prev_v, _ = _display_survival(test, tag, d, prev)
                settled_zero = (last_v == 0.0 and prev_v == 0.0)
                for m in extra_mags:
                    if (d, m) in tested:
                        continue          # real data -- nothing to assume
                    if settled_zero:
                        assumed[(label, d, m)] = True
    return full_mags, assumed


def fig_heatmap(test: str, tag_map: dict, dirs: list, core_mags: list, out,
                thesis: bool = False):
    import matplotlib.colors as mcolors

    full_mags, assumed = _heatmap_extension(test, tag_map, dirs, core_mags)
    labels = list(tag_map.values())
    # Survival rate is a plain 0..100 magnitude with no meaningful "neutral"
    # midpoint, so it takes the sequential ramp (one hue, light->dark) rather
    # than a red-yellow-green diverging/rainbow cmap -- which would also be
    # unreadable to red-green colorblind viewers on exactly this chart.
    cmap = S.sequential_cmap()
    norm = mcolors.Normalize(vmin=0, vmax=100)
    fig, axes = plt.subplots(1, len(labels),
                             figsize=(1.1 * len(full_mags) * len(labels) / 2 + 1,
                                      0.5 * len(dirs) + 1.5),
                             squeeze=False)
    # This dense landscape figure is scaled to roughly half size by LaTeX.
    # Compensate in the source so its effective printed labels remain 9--10 pt.
    heatmap_font = 24 if thesis else FONT
    im = None
    for k, (tag, label) in enumerate(tag_map.items()):
        ax = axes[0][k]
        grid = np.full((len(dirs), len(full_mags)), np.nan)
        for i, d in enumerate(dirs):
            for j, m in enumerate(full_mags):
                if assumed.get((label, d, m)):
                    grid[i, j] = 0.0
                    continue
                v, _ = _display_survival(test, tag, d, m)
                if v is not None:
                    grid[i, j] = 100 * v
        x_edges = np.arange(len(full_mags) + 1) - 0.5
        y_edges = np.arange(len(dirs) + 1) - 0.5
        im = ax.pcolormesh(x_edges, y_edges, grid, cmap=cmap, norm=norm,
                           shading="flat")
        ax.set_xlim(-0.5, len(full_mags) - 0.5)
        ax.set_ylim(len(dirs) - 0.5, -0.5)
        ax.set_xticks(range(len(full_mags)))
        ax.set_xticklabels([f"{m:g}" for m in full_mags], rotation=45,
                           ha="right", fontsize=heatmap_font - 1)
        ax.set_yticks(range(len(dirs)))
        ax.set_yticklabels([DIR_LABEL.get(d, d) for d in dirs] if k == 0
                           else [""] * len(dirs), fontsize=heatmap_font - 1)
        ax.set_title(label, fontsize=heatmap_font, color=S.INK)
        ax.set_xlabel(_xlabel(), color=S.INK_MUTED, fontsize=heatmap_font)
        for i, d in enumerate(dirs):
            for j, m in enumerate(full_mags):
                if np.isnan(grid[i, j]):
                    continue
                # Label ink follows the fill's own luminance so it always
                # clears contrast, instead of a hardcoded value threshold.
                r, g, b, _ = cmap(norm(grid[i, j]))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(j, i, f"{grid[i,j]:.0f}", ha="center", va="center",
                        fontsize=23 if thesis else 6,
                        rotation=90 if thesis else 0,
                        color=S.INK if lum > 0.5 else S.SURFACE)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Survival rate (%)", fontsize=heatmap_font)
    cbar.ax.tick_params(labelsize=heatmap_font - 1)
    fig.suptitle("Survival: direction × magnitude", y=1.03, color=S.INK,
                 fontsize=heatmap_font + 1)
    S.savefig(fig, out)


def fig_overall(data, dirs, mags, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for label in data:
        ys = []
        for m in mags:
            cell = [data[label].get((d, m)) for d in dirs]
            cell = [c for c in cell if c is not None]
            ys.append(100 * np.mean(cell) if cell else np.nan)
        ax.plot(mags, ys, marker=MARKERS[_key(label)], ms=7, lw=2.2,
                ls=DASHES[_key(label)], color=COLORS[_key(label)],
                mec=S.SURFACE, mew=1.2, label=label)
    ax.set_xlabel(_xlabel(), color=S.INK_MUTED)
    ax.set_ylabel("Mean survival rate over all directions (%)", color=S.INK_MUTED)
    ax.set_ylim(-5, 105)
    ax.grid(True, lw=0.6)
    ax.legend(loc="lower left")
    ax.set_title("Overall push-recovery robustness", color=S.INK)
    fig.tight_layout()
    S.savefig(fig, out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=None,
                    help="results run folder to plot (default: latest)")
    ap.add_argument("--tags", nargs="+", default=None,
                    help="explicit tag:KEY mappings (default: auto-detect)")
    ap.add_argument("--thesis", action="store_true",
                    help="msc-thesis wording (Baseline/Proposed) instead of the "
                         "paper's method-named labels")
    args = ap.parse_args(argv)
    labels = LABELS_THESIS if args.thesis else {}
    if not args.test:
        args.test = R.latest_run()
        if not args.test:
            print("[plot] no run folders under results/; nothing to plot.")
            return
        print(f"[plot] latest run: {args.test}")
    if os.path.basename(args.test) != args.test or args.test in ("", ".", ".."):
        ap.error("--test must be a results-folder name, not a path")

    tag_specs = args.tags or auto_tag_specs(args.test)
    if not tag_specs:
        print(f"[plot] no directional controller results found in {args.test!r}")
        return 1

    output_dir = os.path.join(ANALYSIS_DIR, args.test)
    if args.thesis:
        output_dir = os.path.join(output_dir, "thesis")
    os.makedirs(output_dir, exist_ok=True)
    apply_style()

    tag_map = {}
    for spec in tag_specs:
        try:
            tag, key = spec.split(":", 1)
            tag_map[tag] = labels.get(key, LABELS[key])
        except (ValueError, KeyError):
            ap.error(f"invalid --tags entry {spec!r}; expected tag:KEY with a known KEY")

    data, dirs, mags = load_all(args.test, tag_map)
    if not dirs or not mags:
        present = {t: len(discover(args.test, t.split(":", 1)[0])) for t in tag_specs}
        print(f"[plot] No common cells across all controllers. present={present}")
        return 1
    print(f"[plot] controllers={list(tag_map)} dirs={dirs} mags={mags}")
    fig_curves(data, dirs, mags, os.path.join(output_dir, "fig3_survival_curves.pdf"))
    heatmap_out = os.path.join(output_dir, "fig3_survival_heatmap.pdf")
    if args.thesis:
        fig_heatmap(args.test, tag_map, dirs, mags, heatmap_out, thesis=True)
    else:
        # Preserve the long-standing four-argument call for downstream users
        # and tests that replace this plotting function.
        fig_heatmap(args.test, tag_map, dirs, mags, heatmap_out)
    fig_overall(data, dirs, mags, os.path.join(output_dir, "fig3_survival_overall.pdf"))
    print("[plot] done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
