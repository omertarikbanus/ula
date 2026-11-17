#!/usr/bin/env python3
"""Regenerate the four ICRA result figures as white-background vector PDFs.

Reads the archived evaluation cells directly -- nothing is hard-coded except
the run directory names, so re-running this after a re-ladder picks up the new
numbers. See FIGURES.md for what each figure shows and how to cite it.

    python3 make_figures.py [--outdir .]

Requires matplotlib and numpy only.
"""
import argparse, csv, glob, os, re, statistics, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- constants
RESULTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "..", "results"))
RUNS = {
    "ours":  ["20260914_epsilon_s0_n100",
              "20260914_epsilon_s1_n100",
              "20260914_epsilon_s2_n100"],
    "kim":   ["20260913_kim_add_n100"],
    "rudin": ["20260913_rudinaddheight_seed1_n100",
              "20260914_rudinaddheight_seed2_n100",
              "20260914_rudinaddheight_seed3_n100"],
    "v9":    ["20260914_v9_explore_n100_k030"],
}
CKPT = {38: "20260914_epsilon_s0_ckpt38M_n30",
        50: "20260914_epsilon_s0_ckpt50M_n30",
        72: "20260914_epsilon_s0_ckpt72M_n30",
        85: "20260914_epsilon_s0_n100"}

MAGS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
DIRS = ["fwd", "back", "left", "right", "up", "down"]
DIRNAME = {"fwd": "Forward", "back": "Backward", "left": "Left",
           "right": "Right", "up": "Up", "down": "Down"}

# Palette: the light-mode categorical slots 1/2/3, validated colourblind-safe
# under all-pairs viewing (worst CVD dE 9.2, worst normal-vision dE 24.0).
# Do not substitute ad hoc colours -- re-run the validator if you change them.
COL = {"ours": "#2a78d6", "kim": "#eb6834", "rudin": "#1baf7a", "v9": "#898781"}
MARK = {"ours": "o", "kim": "s", "rudin": "^"}          # grayscale/print backup
LABEL = {"ours": "Ours", "kim": "Kim et al.", "rudin": "Rudin et al.", "v9": "v9"}
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

# IEEE two-column geometry, inches.
COL1, COL2 = 3.5, 7.16

# fonttype 42 embeds TrueType; IEEE PDF eXpress rejects the Type 3 default.
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "grid.linewidth": 0.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK3, "ytick.color": INK3, "text.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.transparent": False,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})

# ---------------------------------------------------------------- data
def read_grid(run):
    """{direction: {magnitude: survival%}} from one run's summary.csv files."""
    rows = {}
    for p in glob.glob(os.path.join(RESULTS, run, "*", "*", "summary.csv")):
        m = re.match(r"([a-z]+)_(\d+)(?:p(\d+))?mps$", os.path.basename(os.path.dirname(p)))
        if not m or m.group(1) not in DIRS:
            continue
        mag = float(m.group(2) + "." + (m.group(3) or "0"))
        with open(p) as f:
            rr = list(csv.DictReader(f))
        if rr:
            rows.setdefault(m.group(1), {})[mag] = 100.0 * sum(int(x["survived"]) for x in rr) / len(rr)
    return rows

def pack(runs):
    gs = [read_grid(r) for r in runs]
    # Some ladders carry rungs above 5.0 m/s (kim's `back` runs to 7.0). The
    # fixed 60-cell grid is the scored region, so require those cells and
    # ignore anything beyond them rather than rejecting the run.
    missing = {r: [(d, m) for d in DIRS for m in MAGS if m not in g.get(d, {})]
               for r, g in zip(runs, gs)}
    missing = {r: v for r, v in missing.items() if v}
    if missing:
        sys.exit(f"incomplete run(s), refusing to plot a partial grid: {missing}")
    out = {}
    for d in DIRS:
        cols = [[g[d][m] for g in gs] for m in MAGS]
        out[d] = {"mean": [statistics.mean(c) for c in cols],
                  "sd": [statistics.stdev(c) if len(gs) > 2 else 0.0 for c in cols],
                  "seeds": [[g[d][m] for m in MAGS] for g in gs]}
        out[d]["rowmean"] = sum(out[d]["mean"]) / len(MAGS)
    out["_score"] = sum(out[d]["rowmean"] for d in DIRS) / len(DIRS)
    out["_seedscores"] = [sum(g[d][m] for d in DIRS for m in MAGS) / 60 for g in gs]
    return out

def cliff(mean):
    """Linear interpolation of the 50% survival crossing. None = never crosses."""
    prev = None
    for m, v in zip(MAGS, mean):
        if v < 50:
            if prev is None:
                return m
            pm, pv = prev
            return pm + (pv - 50) / (pv - v) * (m - pm)
        prev = (m, v)
    return None

def finish(fig, ax_list, path):
    for ax in ax_list:
        ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  wrote {os.path.basename(path)}")

# ---------------------------------------------------------------- figures
def fig1(D, out):
    """Survival vs magnitude, one panel per cardinal direction, 3 methods."""
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 3.5), sharex=True, sharey=True)
    for ax, d in zip(axes.ravel(), DIRS):
        ax.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.axhline(50, color=AXIS, lw=0.7, zorder=1)
        for k in ("rudin", "ours"):                      # SD bands under lines
            s = D[k][d]
            if any(x > 0 for x in s["sd"]):
                lo = [max(0, m - e) for m, e in zip(s["mean"], s["sd"])]
                hi = [min(100, m + e) for m, e in zip(s["mean"], s["sd"])]
                ax.fill_between(MAGS, lo, hi, color=COL[k], alpha=0.16, lw=0, zorder=2)
        for k in ("kim", "rudin", "ours"):
            ax.plot(MAGS, D[k][d]["mean"], color=COL[k], lw=1.3, marker=MARK[k],
                    ms=2.8, mew=0, zorder=3, clip_on=False, label=LABEL[k])
        c = cliff(D["ours"][d]["mean"])
        ax.set_title(f"{DIRNAME[d]}   " + (r"$c_{50}$>5.0" if c is None else rf"$c_{{50}}$={c:.2f}"),
                     color=INK, pad=3)
        ax.set_xlim(0.5, 5.0); ax.set_ylim(-2, 104)
        ax.set_xticks([1, 2, 3, 4, 5]); ax.set_yticks([0, 25, 50, 75, 100])
    for ax in axes[1]:
        ax.set_xlabel("push magnitude (m/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("survival (%)")
    h = [Line2D([], [], color=COL[k], lw=1.3, marker=MARK[k], ms=3, mew=0,
                label=LABEL[k]) for k in ("ours", "kim", "rudin")]
    h.append(plt.Rectangle((0, 0), 1, 1, fc=COL["ours"], alpha=0.16, ec="none",
                           label=r"$\pm$1 SD over seeds"))
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06),
               handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    finish(fig, axes.ravel(), os.path.join(out, "fig1_survival_by_direction.pdf"))

def fig2(D, out):
    """50% survival cliff per direction, grouped horizontal bars."""
    fig, ax = plt.subplots(figsize=(COL1, 3.0))
    ax.grid(True, axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    arms = ["ours", "kim", "rudin"]
    h, gap = 0.24, 0.02
    for gi, d in enumerate(DIRS):
        for ai, k in enumerate(arms):
            c = cliff(D[k][d]["mean"])
            censored = c is None
            v = 5.0 if censored else c
            y = gi + (ai - 1) * (h + gap)
            ax.barh(y, v, height=h, color=COL[k], zorder=2,
                    alpha=0.5 if censored else 1.0)
            if censored:
                ax.annotate("", xy=(5.32, y), xytext=(5.02, y), zorder=3,
                            arrowprops=dict(arrowstyle="-|>", color=COL[k],
                                            alpha=0.5, lw=0.8, mutation_scale=6))
                ax.text(5.42, y, ">5.0", va="center", ha="left", fontsize=6, color=INK2)
            else:
                ax.text(v + 0.08, y, f"{v:.2f}", va="center", ha="left",
                        fontsize=6, color=INK)
    ax.set_yticks(range(len(DIRS)))
    ax.set_yticklabels([DIRNAME[d] for d in DIRS], color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, 5.95); ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("50% survival cliff $c_{50}$ (m/s)")
    ax.set_ylim(len(DIRS) - 0.55, -0.55)
    h_ = [plt.Rectangle((0, 0), 1, 1, fc=COL[k], ec="none", label=LABEL[k]) for k in arms]
    ax.legend(handles=h_, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=1.1, columnspacing=1.2, borderaxespad=0.2)
    fig.tight_layout()
    finish(fig, [ax], os.path.join(out, "fig2_cliff_by_direction.pdf"))

def fig3(D, out):
    """The proposed controller's full 6x10 grid, three-seed mean."""
    cmap = LinearSegmentedColormap.from_list("paperblue", BLUE_RAMP)
    M = [D["ours"][d]["mean"] for d in DIRS]
    S = [D["ours"][d]["sd"] for d in DIRS]
    fig, ax = plt.subplots(figsize=(COL2, 1.95))
    im = ax.pcolormesh(range(len(MAGS) + 1), range(len(DIRS) + 1), M, cmap=cmap,
                       vmin=0, vmax=100, edgecolors="white", linewidth=0.8)
    ax.invert_yaxis()
    for i in range(len(DIRS)):
        for j in range(len(MAGS)):
            v = M[i][j]
            ax.text(j + 0.5, i + 0.5,
                    f"{v:.0f}" if v >= 99.95 or v == int(v) else f"{v:.1f}",
                    ha="center", va="center", fontsize=5.8,
                    color="white" if v >= 55 else INK)
    ax.set_xticks([i + 0.5 for i in range(len(MAGS))])
    ax.set_xticklabels([f"{m:.1f}" for m in MAGS])
    ax.set_yticks([i + 0.5 for i in range(len(DIRS))])
    ax.set_yticklabels([DIRNAME[d] for d in DIRS], color=INK2)
    ax.set_xlabel("push magnitude (m/s)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.022, ticks=[0, 50, 100])
    cb.set_label("survival (%)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, color=INK3)
    fig.tight_layout()
    finish(fig, [ax], os.path.join(out, "fig3_ours_survival_grid.pdf"))
    return S

def fig4(D, ck, out):
    """Grid score vs training steps for seed 0, against the reference arms."""
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for k, style in (("v9", (0, (4, 2))), ("rudin", (0, (1, 1.6))), ("kim", (0, (3, 1, 1, 1)))):
        y = D[k]["_score"]
        ax.axhline(y, color=COL[k], lw=0.9, ls=style, zorder=1)
        ax.text(34, y + 0.7, f"{LABEL[k]} {y:.1f}", fontsize=5.8, color=INK2,
                va="bottom", ha="left")
    xs = sorted(ck)
    ax.plot(xs, [ck[x] for x in xs], color=COL["ours"], lw=1.4, marker="o",
            ms=3.2, mew=0, zorder=3)
    ax.plot([85], [ck[85]], marker="o", ms=5, color=COL["ours"], mew=0, zorder=4)
    ax.annotate(f"{ck[85]:.2f}", (85, ck[85]), textcoords="offset points",
                xytext=(-3, 7), fontsize=6.5, color=INK, ha="right", weight="bold")
    ax.set_xlim(33, 91); ax.set_ylim(46, 82)
    ax.set_xticks([40, 50, 60, 70, 80, 90])
    ax.set_yticks([50, 60, 70, 80])
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel("grid survival score")
    fig.tight_layout()
    finish(fig, [ax], os.path.join(out, "fig4_checkpoint_progression.pdf"))

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    print(f"reading cells from {RESULTS}")
    D = {k: pack(v) for k, v in RUNS.items()}
    ck = {n: pack([r])["_score"] for n, r in CKPT.items()}
    print("scores: " + "  ".join(f"{LABEL[k]}={D[k]['_score']:.2f}" for k in RUNS))
    sd = statistics.stdev(D["ours"]["_seedscores"])
    print(f"ours per-seed: {['%.2f' % s for s in D['ours']['_seedscores']]}  sd={sd:.2f}")
    fig1(D, a.outdir); fig2(D, a.outdir); fig3(D, a.outdir); fig4(D, ck, a.outdir)

if __name__ == "__main__":
    main()
