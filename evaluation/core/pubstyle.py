#!/usr/bin/env python3
"""
pubstyle.py — Shared publication-figure style for the paper analysis package.

One apply_style(), one controller color/marker/dash registry, and one
sequential ramp, so every figure script (plot.py, j50.py, journal_plots.py)
renders as one visual system instead of drifting per-script defaults.

Palette provenance: the categorical hexes and the sequential blue ramp are the
dataviz-skill reference palette (references/palette.md), checked with
scripts/validate_palette.js. Slots 1-3 (B, X, Y -- the controllers in the
paper's main comparison) pass the ALL-PAIRS categorical check in both light
and dark mode (light: worst CVD ΔE 9.2, worst normal-vision ΔE 24.0; dark:
9.4 / 20.9) -- the strict test needed because any two lines/bars can sit next
to each other. Slots 4-5 (Z, Z2 -- optional ablation series, not part of the
three-way comparison) only clear the weaker ADJACENT-pair check, so they
always carry a distinct marker + dash on top of hue: identity never depends on
color alone once a 4th or 5th series is on the same axes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

# --- chart chrome (palette.md "Chart chrome & ink", light surface) ---------
# Print pages are pure white, not the app's off-white #fcfcfb chart surface;
# every other chrome token (gridline, ink) is the palette's light-mode value.
SURFACE = "#ffffff"
INK = "#0b0b0b"                # primary ink: titles, direct labels
INK_MUTED = "#52514e"          # secondary ink: axis titles, annotations
INK_FAINT = "#898781"          # muted ink: tick labels (palette's axis/labels role)
GRID = "#e1e0d9"               # hairline gridline, one step off surface
BASELINE = "#c3c2b7"           # axis / baseline rule

# --- categorical registry: one entry per controller key ---------------------
# (label, color, marker, dash-pattern).
#
# The paper's three arms are kim / rudin / ours. They deliberately reuse the
# colour+marker+dash slots that were all-pairs validated for the old B/X/Y
# three-way comparison (validate_palette.js slots 1-3), so the validation still
# holds and printed/CVD separation is unchanged -- only the labels moved.
#
# The legacy keys below them are kept so historical figures still re-render;
# they are NOT arms in this paper. See core/controllers.py RETIRED.
CONTROLLER_STYLE = {
    # --- the paper's three arms (validated slots 1-3) ---
    "kim":   ("Kim et al.",   "#2a78d6", "o", "-"),
    "ours":  ("Ours",         "#eb6834", "s", "--"),
    "rudin": ("Rudin et al.", "#1baf7a", "^", "-."),
    # --- legacy keys, historical figures only ---
    "B":  ("WBC+MPC (baseline)",           "#2a78d6", "o", "-"),
    "X":  ("RL, force-trained",            "#eb6834", "s", "--"),
    "Y":  ("RL, no-force-trained",         "#1baf7a", "^", "-."),
    "Z":  ("RL, W=10+fz250 (260804)",      "#eda100", "D", ":"),
    "Z2": ("RL, fz=70N vertical, 20M (260804)", "#e87ba4", "v", (0, (3, 1, 1, 1))),
    # Colour validated against every series above: worst-case separation is
    # deutan dE 14.1 (vs Y) and normal-vision dE 19.1 (vs Z2), both clear of
    # the 8 / 15 floors. A purple was tried first and failed hard against the
    # baseline blue (deutan dE 2.7).
    "Beta":  ("RL over WBIC (Beta1)", "#00868b", "X", (0, (5, 2))),
    "Beta2": ("RL over WBIC (Beta2)", "#7a4fb5", "*", (0, (1, 1))),
    "Beta3": ("RL over WBIC (Beta3)", "#a83f6e", "P", (0, (5, 1))),
    # Adjacent to Beta3 in the series list (its direct predecessor) and clears
    # that pair easily: dE 26.8 normal-vision, 12.7/20.4 CVD. Weak against Y
    # specifically (dE 11.0 normal-vision -- both read as "muted green" despite
    # a 70 degree hue difference) but Gamma1 and Y never appear in the same
    # comparison (Beta-line progression vs the older X/Y force-ablation), and
    # every other neighbor (Z, B) passes clean -- see validate_palette.js.
    "Gamma1": ("RL over WBIC (Gamma1)", "#6b8e23", "h", (0, (2, 2))),
}
# results-dir tag -> controller key, for scripts that only carry the tag.
# "wbic" maps to the current arm, not the legacy "B" entry: the tag is storage
# (the saved baseline directory is named that and cannot be renamed without
# breaking j50.py), while the key selects the paper-facing label.
TAG_TO_KEY = {"wbic": "kim", "rl_rudin": "rudin", "rl_ours": "ours",
              "rl_X": "X", "rl_Y": "Y", "rl_Z": "Z", "rl_Z2": "Z2",
              "rl_Beta": "Beta", "rl_Beta2": "Beta2", "rl_Beta3": "Beta3",
              "rl_Gamma1": "Gamma1"}

# Legacy MSc-thesis label override (thesis=True in controller_style() or
# apply_style() callers). Keep the baseline wording, but describe the proposed
# method by its full hierarchical residual-learning interface rather than only
# one of its action channels. Color, marker, and dash are unchanged.
THESIS_CONTROLLER_LABEL = {
    "kim": "Baseline (WBC+MPC)",
    "ours": "Proposed (hierarchical residual)",
    "B": "Baseline (WBC+MPC)",
    "X": "Proposed (hierarchical residual)",
    "Beta3": "Proposed (hierarchical residual)",
}

# --- sequential ramp (palette.md "Sequential hue": blue, steps 100->700) ---
# For magnitude heatmaps (e.g. survival %) -- never a rainbow/diverging cmap
# for a plain 0..max quantity with no meaningful "neutral" midpoint.
SEQUENTIAL_BLUE_STEPS = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
    "#184f95", "#104281", "#0d366b",
]

# Common journal column widths (inches); adjust per venue if needed.
FIG_WIDTH_1COL_IN = 3.5
FIG_WIDTH_2COL_IN = 7.16
# msc-thesis body text width: measured directly off the compiled thesis.pdf
# (metu.cls, documentclass ms/12pt/oneandhalf) via the widest text block
# across a sample of body pages -- 424pt = 5.89in. Figures built at this
# width render their 9pt labels 1:1 when included at `width=\textwidth`,
# instead of being designed for the 7.16in two-column journal width and then
# shrunk ~18% (or more, for multi-panel figures wider than one journal
# column) when dropped into the thesis.
FIG_WIDTH_THESIS_IN = 5.9

BASE_FONT_PT = 10.5


def apply_style(base_font: int = BASE_FONT_PT) -> None:
    """Apply the shared rcParams. Call once per script, before plotting."""
    mpl.rcParams.update({
        "font.family": "serif",
        # Tinos is an installed TrueType, metric-compatible substitute for
        # Times New Roman -- the same visual family as the thesis body font
        # (TeX's `times` package, msc-thesis/metu.cls: \RequirePackage{times})
        # -- and Matplotlib's Type42 PDF export embeds it cleanly. Nimbus
        # Roman's CFF/OpenType outlines get mislabeled
        # by that exporter: poppler reports "Mismatch between font type and
        # embedded font file" on every figure (verified: reproduces on a
        # blank plot with only the font changed, absent with DejaVu Serif or
        # Liberation Serif) -- a real risk for strict PDF/A-style submission
        # checkers even though common viewers render it fine regardless.
        "font.serif": ["Tinos", "Times New Roman", "Liberation Serif",
                       "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font,
        "axes.titlesize": base_font,
        "axes.labelsize": base_font,
        # Keep the smallest plotted text at 9 pt in figures designed at the
        # thesis text width.  Several thesis figures are multi-panel and are
        # scaled slightly by \includegraphics, so anything smaller here falls
        # below a readable print size after placement.
        "xtick.labelsize": base_font - 1,
        "ytick.labelsize": base_font - 1,
        "legend.fontsize": base_font - 1,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_FAINT,
        "ytick.color": INK_FAINT,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        # Embed real glyph outlines (TrueType) instead of matplotlib's default
        # Type 3 bitmap fonts in vector output -- IEEE/Elsevier/Springer
        # figure-submission checks reject Type 3, and it doesn't scale cleanly.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def sequential_cmap(name: str = "pub_seq_blue"):
    """A single-hue, light->dark colormap for magnitude heatmaps."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, SEQUENTIAL_BLUE_STEPS)


def controller_style(key_or_tag: str, thesis: bool = False):
    """(label, color, marker, dash) for a controller KEY ('X') or tag ('rl_X').

    thesis=True swaps in THESIS_CONTROLLER_LABEL for B/X (falls back to the
    normal paper label for any other key, e.g. Y/Z/Z2 ablations that never
    appear in the thesis's 2-way comparison)."""
    key = TAG_TO_KEY.get(key_or_tag, key_or_tag)
    label, color, marker, dash = CONTROLLER_STYLE[key]
    if thesis and key in THESIS_CONTROLLER_LABEL:
        label = THESIS_CONTROLLER_LABEL[key]
    return label, color, marker, dash


def savefig(fig, out_path_noext, formats=("pdf", "png")) -> None:
    """Save *fig* under every extension in *formats*, log each path, close it."""
    out_path_noext = Path(out_path_noext)
    out_path_noext.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        path = out_path_noext.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
        print(f"[pubstyle] wrote {path}")
    import matplotlib.pyplot as plt
    plt.close(fig)
