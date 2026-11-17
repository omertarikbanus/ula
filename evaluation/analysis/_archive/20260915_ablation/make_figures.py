#!/usr/bin/env python3
"""Figures for the three-seed channel-ablation campaign (ICRA).

Regenerate:  python3 make_figures.py
Reads the archived cells under evaluations/results/ws_grid_s{0,1,2}_*/ and
writes white-background vector PDFs beside this file.

Palette: the dataviz reference instance, validated with scripts/validate_palette.js.
  5 ablation hues (slots 1-5) PASS every gate in light and dark; light mode
  WARNs on contrast for aqua/yellow/magenta, so every series is direct-labelled
  (the relief rule). The unablated arm is chrome, not a categorical slot: a
  dashed neutral reference line, always labelled.
"""
import csv, glob, os, re, math
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

DIRS = ["fwd", "back", "left", "right", "up", "down"]
DIRLAB = {"fwd": "forward", "back": "backward", "left": "left", "right": "right",
          "up": "up", "down": "down"}
MAGS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
ARMS = ["no_footsteps", "no_gait", "no_velocity", "no_grf", "no_height"]
def tab(ax, label, color, y=1.045):
    """Ink title over a short colored rule.

    Titles must wear an ink token, not the series color: three of the five
    validated hues sit below 3:1 on the light surface (aqua 2.74, yellow 2.11,
    magenta 2.62), so colored title text is a legibility bug. The rule beneath
    carries identity instead, and the marker shape carries it again.
    """
    ax.set_title(label, pad=7, color=INK2)
    ax.add_line(Line2D([0.0, 0.16], [y, y], transform=ax.transAxes, color=color,
                       lw=2.4, solid_capstyle="butt", clip_on=False, zorder=6))


ARMLAB = {"no_footsteps": "foothold", "no_gait": "gait rate",
          "no_velocity": "body velocity", "no_grf": "stance force",
          "no_height": "body height"}
# Validated categorical slots 1-5, fixed order, never cycled.
COL = {"no_footsteps": "#2a78d6", "no_gait": "#eb6834", "no_velocity": "#1baf7a",
       "no_grf": "#eda100", "no_height": "#e87ba4"}
# Within a facet the series ARE the six push directions, so direction carries the
# hue and the arm is named in the panel title. Validated slots 1-6, fixed order:
# worst adjacent CVD dE 9.1 light / 8.4 dark, normal-vision 19.6 / 19.3.
DCOL = {"fwd": "#2a78d6", "back": "#eb6834", "left": "#1baf7a",
        "right": "#eda100", "up": "#e87ba4", "down": "#008300"}
DMARK = {"fwd": "o", "back": "s", "left": "^", "right": "D", "up": "v", "down": "P"}
MARK = {"no_footsteps": "o", "no_gait": "s", "no_velocity": "^",
        "no_grf": "D", "no_height": "v"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
# Documented diverging pair: blue <-> red, neutral gray midpoint.
DIVERGE = LinearSegmentedColormap.from_list("d", ["#d03b3b", "#f0efec", "#2a78d6"])
SEQ = LinearSegmentedColormap.from_list("s", ["#cde2fb", "#0d366b"])
COL1, COL2 = 3.5, 7.16

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,          # TrueType; PDF eXpress rejects Type 3
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK2, "text.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

CELL = re.compile(r"^([a-z]+)_(\d+(?:p\d+)?)mps$")


def load():
    raw = defaultdict(list)
    pat = os.path.join(ROOT, "results", "ws_grid_s*", "rl_*", "*", "summary.csv")
    for s in glob.glob(pat):
        m = CELL.match(os.path.basename(os.path.dirname(s)))
        if not m:
            continue
        rd = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(s))))
        seed = int(rd[len("ws_grid_s")])
        arm = rd.split(f"ws_grid_s{seed}_")[1]
        key = (seed, arm, m.group(1), float(m.group(2).replace("p", ".")))
        with open(s, newline="") as fh:
            raw[key] = [int(float(r["survived"])) for r in csv.DictReader(fh)
                        if r.get("survived") not in (None, "")]
    if not raw:
        raise SystemExit(f"no cells matched {pat}")
    return raw


RAW = load()
SEEDS = sorted({k[0] for k in RAW})


def surv(arm, d, m, seeds=None):
    ep = [e for s in (SEEDS if seeds is None else seeds) for e in RAW[(s, arm, d, m)]]
    return 100.0 * sum(ep) / len(ep)


def curve(arm, d, seeds=None):
    return [surv(arm, d, m, seeds) for m in MAGS]


def c50(arm, d, seeds=None):
    """Linear interpolation between the rungs straddling 50%. None = censored."""
    pts = list(zip(MAGS, curve(arm, d, seeds)))
    for (x1, s1), (x2, s2) in zip(pts, pts[1:]):
        if s1 >= 50 >= s2 and s1 != s2:
            return x1 + (s1 - 50) * (x2 - x1) / (s1 - s2)
    return None


def score(arm, seeds=None):
    return sum(surv(arm, d, m, seeds) for d in DIRS for m in MAGS) / 60.0


# ---------------------------------------------------------------- figure A
def fig_importance():
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    base = score("full")
    order = sorted(ARMS, key=lambda a: score(a))
    ys = np.arange(len(order))
    for i, arm in enumerate(order):
        d = score(arm) - base
        ax.barh(i, d, height=0.52, color=COL[arm], zorder=2,
                edgecolor="white", linewidth=0.8)
        # Per-seed replicates: the claim is not one number, it is three.
        for s in SEEDS:
            ax.plot(score(arm, (s,)) - score("full", (s,)), i, marker=MARK[arm],
                    ms=3.2, mfc="white", mec=INK2, mew=0.7, zorder=4, ls="none")
        # Left of the bar end AND left of the seed markers, which cluster there.
        lo = min([score(arm, (s_,)) - score("full", (s_,)) for s_ in SEEDS] + [d])
        ax.text(lo - 0.45, i, f"{d:+.1f}", va="center", ha="right",
                fontsize=6.5, color=INK, zorder=5)
    ax.axvline(0, color=INK2, lw=0.8, zorder=3)
    ax.set_yticks(ys, [ARMLAB[a] for a in order])
    ax.set_xlabel("change in grid survival (pp)")
    ax.set_xlim(-17.4, 1.2)
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"unablated reference = {base:.1f}% grid survival", fontsize=6.5,
                 color=MUTED, loc="left", pad=4)
    ax.plot([], [], marker="o", ms=3.2, mfc="white", mec=INK2, mew=0.7, ls="none",
            label="individual training seeds")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90))
    fig.savefig(os.path.join(HERE, "figA_channel_importance.pdf"))
    plt.close(fig)
    return order


# ---------------------------------------------------------------- figure B
def fig_matrix():
    fig, ax = plt.subplots(figsize=(COL1, 2.25))
    M = np.full((len(ARMS), len(DIRS)), np.nan)
    txt = [["" for _ in DIRS] for _ in ARMS]
    for i, arm in enumerate(ARMS):
        for j, d in enumerate(DIRS):
            f, a = c50("full", d), c50(arm, d)
            if f is None or a is None:
                txt[i][j] = "cens"
            else:
                M[i, j] = a - f
                txt[i][j] = f"{a - f:+.2f}"
    norm = TwoSlopeNorm(vmin=-1.9, vcenter=0.0, vmax=1.3)
    # A censored pair has no threshold to difference. Fill it deliberately so the
    # column reads as "not measurable", never as a hole in the collection.
    for i in range(len(ARMS)):
        for j in range(len(DIRS)):
            if txt[i][j] == "cens":
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#f4f3f0",
                                           edgecolor="white", linewidth=0.9, zorder=1))
    ax.pcolormesh(np.arange(len(DIRS) + 1), np.arange(len(ARMS) + 1), M,
                  cmap=DIVERGE, norm=norm, edgecolors="white", linewidth=0.9)
    for i in range(len(ARMS)):
        for j in range(len(DIRS)):
            v = M[i, j]
            ink = "white" if (v == v and abs(v) > 1.3) else INK
            ax.text(j + 0.5, i + 0.5, txt[i][j], ha="center", va="center",
                    fontsize=5.8, color=MUTED if txt[i][j] == "cens" else ink)
    ax.set_xticks(np.arange(len(DIRS)) + 0.5, [DIRLAB[d] for d in DIRS], rotation=30, ha="right")
    ax.set_yticks(np.arange(len(ARMS)) + 0.5, [ARMLAB[a] for a in ARMS])
    ax.invert_yaxis()
    ax.set_xlim(0, len(DIRS)); ax.set_ylim(len(ARMS), 0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    sm = plt.cm.ScalarMappable(cmap=DIVERGE, norm=norm)
    cb = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("$\\Delta$ 50% survival threshold (m/s)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, length=2, color=MUTED)
    cb.outline.set_visible(False)
    fig.savefig(os.path.join(HERE, "figB_dc50_matrix.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- figure C
def fig_inversion():
    """The headline: one channel, opposite signs in two directions."""
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.95), sharey=True)
    for ax, d in zip(axes, ("left", "down")):
        ax.plot(MAGS, curve("full", d), color=MUTED, lw=1.4, ls=(0, (3.5, 2)),
                marker="", zorder=3)
        ax.plot(MAGS, curve("no_footsteps", d), color=COL["no_footsteps"], lw=1.6,
                marker="o", ms=3.0, mfc="white", mew=1.1, zorder=4)
        ax.axhline(50, color=INK2, lw=0.6, ls=":", zorder=2)
        f, a = c50("full", d), c50("no_footsteps", d)
        ax.annotate("", xy=(a, 50), xytext=(f, 50),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK,
                                    shrinkA=0, shrinkB=0))
        ax.text((f + a) / 2, 58, f"{a - f:+.2f} m/s", ha="center", fontsize=6.5,
                color=INK, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92))
        ax.set_title(f"{DIRLAB[d]} push", pad=3)
        ax.set_xlabel("disturbance (m/s)")
        ax.set_xlim(0.3, 5.2); ax.set_ylim(-4, 108)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("survival (%)")
    axes[0].text(0.55, 12, "unablated", color=MUTED, fontsize=6.2, style="italic")
    axes[0].text(0.55, 30, "foothold\nremoved", color=COL["no_footsteps"], fontsize=6.2)
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(os.path.join(HERE, "figC_footstep_inversion.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- figure D
def fig_facets():
    """One panel per ablated channel; within a panel, one curve per direction.

    Direction carries the hue here, not the arm. Six same-coloured curves are
    unreadable: the whole point of the panel is WHICH direction moved, and the
    arm is already named in the title. Hue is consistent across panels, so a
    direction keeps its colour everywhere in the figure.

    NOT a direction-average. Averaging cancels the foothold channel's sign
    inversion -- its `down` gain offsets its lateral losses and the worst
    channel would read as mild. The unablated arm appears per direction as a
    faint line of the same hue, so each curve is read against its own reference.
    """
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 3.25), sharex=True, sharey=True)
    for ax, arm in zip(axes.ravel(), ARMS + [None]):
        if arm is None:
            ax.axis("off")
            h = [Line2D([], [], color=DCOL[d], lw=1.6, marker=DMARK[d], ms=3.6,
                        mfc="white", mew=1.0, label=DIRLAB[d]) for d in DIRS]
            h.append(Line2D([], [], color=MUTED, lw=1.0, alpha=0.55,
                            label="unablated, same direction"))
            ax.legend(handles=h, loc="center", fontsize=6.5, handlelength=2.3,
                      labelspacing=0.62, title="push direction",
                      title_fontsize=6.8, alignment="left")
            continue
        for d in DIRS:                      # reference first, so it sits behind
            ax.plot(MAGS, curve("full", d), color=DCOL[d], lw=0.9, alpha=0.32, zorder=2)
        for d in DIRS:
            ax.plot(MAGS, curve(arm, d), color=DCOL[d], lw=1.5, marker=DMARK[d],
                    ms=3.0, mfc="white", mew=0.9, zorder=4)
        ax.set_title(ARMLAB[arm] + " removed", pad=4, color=INK, fontweight="bold")
        ax.axhline(50, color=INK2, lw=0.5, ls=":", zorder=3)
        ax.set_xlim(0.3, 5.2); ax.set_ylim(-4, 108)
        ax.grid(True, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if arm == "no_footsteps":
            halo = dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.9)
            ax.annotate("down gains", xy=(4.75, surv(arm, "down", 4.5)),
                        xytext=(2.15, 62), fontsize=6.0, color=DCOL["down"],
                        fontweight="bold", bbox=halo, zorder=7,
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=DCOL["down"],
                                        connectionstyle="arc3,rad=-0.3"))
            ax.annotate("left, right collapse", xy=(2.5, surv(arm, "left", 2.5)),
                        xytext=(0.5, 13), fontsize=6.0, color=INK,
                        bbox=halo, zorder=7,
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK,
                                        connectionstyle="arc3,rad=0.25"))
    for ax in axes[1]:
        ax.set_xlabel("disturbance (m/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("survival (%)")
    fig.subplots_adjust(wspace=0.10, hspace=0.34)
    fig.savefig(os.path.join(HERE, "figD_channel_facets.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- figure E
def fig_grids():
    """The whole dataset: survival heat grid per arm."""
    fig, axes = plt.subplots(1, 6, figsize=(COL2, 1.85), sharey=True)
    for ax, arm in zip(axes, ["full"] + ARMS):
        A = np.array([[surv(arm, d, m) for m in MAGS] for d in DIRS])
        ax.pcolormesh(np.arange(len(MAGS) + 1), np.arange(len(DIRS) + 1), A,
                      cmap=SEQ, vmin=0, vmax=100, edgecolors="white", linewidth=0.4)
        tab(ax, "unablated" if arm == "full" else ARMLAB[arm],
            INK2 if arm == "full" else COL[arm], y=1.03)
        ax.set_xticks([0.5, 4.5, 9.5], ["0.5", "2.5", "5.0"])
        ax.invert_yaxis()
        ax.set_xlim(0, len(MAGS)); ax.set_ylim(len(DIRS), 0)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("m/s", fontsize=6)
    axes[0].set_yticks(np.arange(len(DIRS)) + 0.5, [DIRLAB[d] for d in DIRS])
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axes, fraction=0.012, pad=0.012)
    cb.set_label("survival (%)", fontsize=6.5, rotation=270, labelpad=10)
    cb.ax.tick_params(labelsize=6, length=2, color=MUTED)
    cb.outline.set_visible(False)
    fig.savefig(os.path.join(HERE, "figE_survival_grids.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    order = fig_importance()
    fig_matrix(); fig_inversion(); fig_facets(); fig_grids()
    print(f"seeds {SEEDS},  {len(RAW)} cells,  "
          f"{sum(len(v) for v in RAW.values())} episodes")
    print("grid score:  " + "  ".join(
        f"{a}={score(a):.2f}" for a in ["full"] + ARMS))
    print("per-seed unablated: " + " / ".join(f"{score('full',(s,)):.2f}" for s in SEEDS))
    print("down  full -> no_footsteps: "
          f"{c50('full','down'):.2f} -> {c50('no_footsteps','down'):.2f}")
    print("wrote figA..figE")
