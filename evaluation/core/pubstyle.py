#!/usr/bin/env python3
"""
pubstyle.py — Shared publication-figure style for the paper analysis package.

One apply_style(), one controller color/marker/dash registry, and one
sequential ramp, so every figure script (plot.py, j50.py, journal_plots.py)
renders as one visual system instead of drifting per-script defaults.

Palette provenance: the categorical hexes and the sequential blue ramp are the
dataviz-skill reference palette (references/palette.md), checked with
scripts/validate_palette.js. The three controller colors pass the ALL-PAIRS
categorical check in both light and dark mode (light: worst CVD ΔE 9.2, worst
normal-vision ΔE 24.0; dark: 9.4 / 20.9) -- the strict test needed because any
two lines/bars can sit next to each other. Each series also has its own marker
and dash, so identity never depends on color alone.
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
CONTROLLER_STYLE = {
    "kim":   ("Kim et al.",   "#2a78d6", "o", "-"),
    "ours":  ("Ours",         "#eb6834", "s", "--"),
    "rudin": ("Rudin et al.", "#1baf7a", "^", "-."),
}
# results-dir tag -> controller key, for scripts that only carry the tag.
TAG_TO_KEY = {"wbic": "kim", "rl_rudin": "rudin", "rl_ours": "ours"}

# MSc-thesis label override (thesis=True in controller_style()): describes the
# proposed method by its full hierarchical residual-learning interface rather
# than only one of its action channels. Color, marker, and dash are unchanged.
THESIS_CONTROLLER_LABEL = {
    "kim": "Baseline (WBC+MPC)",
    "ours": "Proposed (hierarchical residual)",
}

# --- sequential ramp (palette.md "Sequential hue": blue, steps 100->700) ---
# For magnitude heatmaps (e.g. survival %) -- never a rainbow/diverging cmap
# for a plain 0..max quantity with no meaningful "neutral" midpoint.
SEQUENTIAL_BLUE_STEPS = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
    "#184f95", "#104281", "#0d366b",
]

# Two-column journal width (inches); adjust per venue if needed.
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
    """(label, color, marker, dash) for a controller KEY ('ours') or tag ('rl_ours').

    thesis=True swaps in THESIS_CONTROLLER_LABEL for kim/ours (rudin, which is
    not in the thesis's 2-way comparison, keeps its paper label)."""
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
