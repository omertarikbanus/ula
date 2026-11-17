"""Figures for the ICRA record. Regenerate with: python3 scripts/make_plots.py"""
import csv, math
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REC = Path(__file__).resolve().parent.parent
DIRS = ["fwd","back","left","right","up","down"]
TITLE = {"fwd":"Forward","back":"Backward","left":"Left","right":"Right",
         "up":"Upward","down":"Downward"}
STYLE = {"WBIC":       dict(color="#444444", marker="o", ls="-",  lw=1.8),
         "gamma5@4M":  dict(color="#0072B2", marker="s", ls="-",  lw=1.8),
         "gamma7":     dict(color="#D55E00", marker="^", ls="--", lw=1.8)}

def wilson(s, n, z=1.96):
    if n == 0: return 0.0, 1.0
    p = s/n; den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return max(0.0, c-h), min(1.0, c+h)

rows = list(csv.DictReader((REC/"data"/"survival_cells.csv").open()))

# ---- Figure 1: survival vs impulse, six panels ----
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
for ax, dn in zip(axes.ravel(), DIRS):
    for ctrl, st in STYLE.items():
        pts = sorted((int(r["impulse_Ns"]), int(r["survived"]), int(r["episodes"]))
                     for r in rows if r["direction"] == dn and r["controller"] == ctrl)
        x = [p[0] for p in pts]
        y = [p[1]/p[2] for p in pts]
        lo = [max(0.0, y[i] - wilson(p[1], p[2])[0]) for i, p in enumerate(pts)]
        hi = [max(0.0, wilson(p[1], p[2])[1] - y[i]) for i, p in enumerate(pts)]
        ax.errorbar(x, y, yerr=[lo, hi], label=ctrl, capsize=2, ms=4, **st)
    ax.axhline(0.5, color="0.75", lw=0.8, ls=":", zorder=0)
    ax.set_title(TITLE[dn], fontsize=11)
    ax.set_xlabel("impulse (N·s)")
    ax.set_ylim(-0.04, 1.04)
    ax.grid(alpha=0.25, lw=0.5)
for ax in axes[:, 0]:
    ax.set_ylabel("survival rate")
axes[0, 0].legend(fontsize=9, loc="lower left")
fig.suptitle("Survival vs. impulse, 128 episodes per cell (95% Wilson intervals)",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(REC/"03_results"/"j50_ladder"/"plots"/"survival_curves.png", dpi=200)
fig.savefig(REC/"03_results"/"j50_ladder"/"plots"/"survival_curves.pdf")
print("wrote survival_curves.{png,pdf}")

# ---- Figure 2: capability across training ----
ck = list(csv.DictReader((REC/"data"/"checkpoint_trajectory.csv").open()))
g5 = [(int(r["msteps"]), float(r["rate"]), int(r["survived"]), int(r["episodes"]))
      for r in ck if r["label"].startswith("g5")]
g7 = [(int(r["msteps"]), float(r["rate"]), int(r["survived"]), int(r["episodes"]))
      for r in ck if r["label"].startswith("g7")]
fig2, ax = plt.subplots(figsize=(7.5, 4.6))
for series, lab, st in ((sorted(g5), "gamma5 (fixed ceiling, seed 0)", STYLE["gamma5@4M"]),
                        (sorted(g7), "gamma7 (ramped ceiling, seed 21)", STYLE["gamma7"])):
    x = [p[0] for p in series]; y = [p[1] for p in series]
    lo = [max(0.0, y[i] - wilson(p[2], p[3])[0]) for i, p in enumerate(series)]
    hi = [max(0.0, wilson(p[2], p[3])[1] - y[i]) for i, p in enumerate(series)]
    ax.errorbar(x, y, yerr=[lo, hi], label=lab, capsize=2, ms=4, **st)
sel = [p for p in g5 if p[0] == 34][0]
ax.annotate("evaluated checkpoint", xy=(34, sel[1]), xytext=(24, sel[1]+0.075),
            fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.9))
# gamma7 block-to-step correction (manifest labels blocks 11-12 as 2M each)
ax.set_xlabel("training steps (M)  —  gamma7 x-axis is manifest block index × 2 M, "
              "see checkpoint_trajectory/README.md")
ax.set_ylabel("pooled survival on fixed rungs")
ax.set_title("Capability across training (384 episodes per checkpoint)")
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=9, loc="lower right")
fig2.tight_layout()
fig2.savefig(REC/"01_training"/"plots"/"capability_vs_steps.png", dpi=200)
fig2.savefig(REC/"01_training"/"plots"/"capability_vs_steps.pdf")
print("wrote capability_vs_steps.{png,pdf}")
