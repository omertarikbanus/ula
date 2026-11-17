"""Three-arm shared-ladder analysis: Kim et al. (WBIC), Ours (gamma5@4M), Rudin et al.

Regenerates every three-arm number in this record from the raw per-episode data.
Nothing is re-simulated; the three ladders were measured separately and share an
identical protocol (same rungs, seed 42, nominal init, 0.8 m/s, onset after three
gait cycles, `phase_window_v2` scoring), so their cells pair episode-for-episode.

The J50 estimator is the one in `gen_results.py` -- linear interpolation of the
first downward 50% crossing, 4000-draw bootstrap at seed 7 -- and NOT the Firth
fitter in `evaluations/j50.py`, which does not converge on this data (see
`docs/OPEN_ITEMS.md`). Running this script reproduces WBIC and gamma5@4M exactly
as published in `data/j50.csv`, which is the check that the estimator is sound;
that comparison is asserted below, so the script fails loudly if it ever drifts.

Two survival rules are reported for the Rudin arm:
  z-band     -- this record's shared rule, 0.20 <= z <= 0.75 m for 5.5 s. The
                rule every arm is scored under, and the primary result.
  fall rule  -- legged_gym's own termination (base contact, |pitch| > 1.0,
                |roll| > 0.8), recorded per episode in that arm's force_audit.
                Reported because the Rudin arm walks at ~0.206 m, 6 mm above the
                z-band floor, so a shallow dip scores as a failure without a
                fall. It is a robustness check on the scoring rule, not a
                second headline, and it exists for that arm alone.

    python3 scripts/rudin_analyze.py

Writes into `data/`: three_arm_cells.csv, three_arm_j50.csv,
three_arm_cell_tests.csv, three_arm_cells_n100.csv, three_arm_j50_n100.csv,
and the figure under `03_results/rudin_ladder/plots/`.
"""
import csv
import json
import math
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

RES = Path("/home/tarik/ula/evaluation/results")
REC = Path(__file__).resolve().parent.parent

# controller tag -> (source cell directory, display name)
ARMS = {
    "kim":   (RES / "20260909_j50_ladder" / "wbic",       "Kim et al. (WBIC)"),
    "ours":  (RES / "20260909_j50_ladder" / "rl_X",       "Ours (gamma5@4M)"),
    "rudin": (RES / "20260911_rudin_ladder" / "rl_rudin", "Rudin et al."),
}
RUDIN_FALL = "rudin_fall"            # same cells, scored by legged_gym's rule
DIRS = ["fwd", "back", "left", "right", "up", "down"]
N_SUB = 100                          # the "100 runs per cell" subset
BOOT, BOOT_SEED = 4000, 7

# Published values this script must reproduce, from data/j50.csv. If the
# estimator or the raw data ever changes, this assertion is the alarm.
PUBLISHED = {("fwd", "kim"): 46.40, ("fwd", "ours"): 46.11,
             ("back", "kim"): 66.47, ("back", "ours"): 63.78,
             ("left", "kim"): 24.52, ("left", "ours"): 37.96,
             ("right", "kim"): 21.40, ("right", "ours"): 36.44,
             ("up", "kim"): 39.94, ("up", "ours"): 40.92,
             ("down", "kim"): 91.50, ("down", "ours"): 101.96}


def truthy(v):
    return str(v).strip() in ("1", "True", "true")


def read_cell(d):
    """Per-episode outcomes, ordered by the episode index the runner assigned.

    Episode i is seeded by its index alone, so the first N rows of a 128-episode
    cell are exactly what an N-episode run of the same cell would have produced.
    That is what makes the n=100 tables a subset rather than an approximation.
    """
    rows = list(csv.DictReader((d / "summary.csv").open()))
    key = "episode" if "episode" in rows[0] else "run"   # RL vs native baseline
    idx = [int(r[key]) for r in rows]
    if sorted(idx) != list(range(min(idx), min(idx) + len(idx))):
        raise SystemExit(f"{d}: episode indices are not contiguous")
    order = sorted(range(len(rows)), key=lambda i: idx[i])
    return [truthy(rows[i]["survived"]) for i in order]


def read_recipe_rule(d):
    """legged_gym's own fall verdict per episode, ordered the same way."""
    eps = json.load((d / "force_audit.json").open())["episodes"]
    eps = sorted(eps, key=lambda e: e["episode"])
    return [bool(e["survived_recipe_rule"]) for e in eps]


def load():
    """{direction: {impulse: {arm: [per-episode survived]}}}"""
    data = {}
    for arm, (src, _) in ARMS.items():
        for cell in sorted(src.glob("*Ns")):
            m = re.fullmatch(r"([a-z]+)_(\d+)Ns", cell.name)
            if not m:
                continue
            dn, imp = m.group(1), int(m.group(2))
            out = data.setdefault(dn, {}).setdefault(imp, {})
            out[arm] = read_cell(cell)
            if arm == "rudin":
                fall = read_recipe_rule(cell)
                if len(fall) != len(out[arm]):
                    raise SystemExit(f"{cell}: audit/summary length mismatch")
                out[RUDIN_FALL] = fall
    return data


def wilson(s, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = s / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def j50_point(pts):
    """First downward 50% crossing, linearly interpolated. gen_results.py."""
    pts = sorted(pts)
    for (x0, p0), (x1, p1) in zip(pts, pts[1:]):
        if p0 >= 0.5 > p1:
            return x0 + (p0 - 0.5) * (x1 - x0) / (p0 - p1)
    return None


def censor(cd):
    """Why a crossing is missing: the ladder does not bracket this arm."""
    rates = [s / n for s, n in cd.values()]
    xs = sorted(cd)
    if min(rates) >= 0.5:
        return f">{xs[-1]}"      # still above 50% at the top rung
    if max(rates) < 0.5:
        return f"<{xs[0]}"       # already below 50% at the bottom rung
    return "non-monotone"        # brackets exist but no downward crossing


def j50_boot(cd, rng):
    pts = [(x, s / n) for x, (s, n) in cd.items()]
    point = j50_point(pts)
    draws = []
    for _ in range(BOOT):
        rs = [(x, sum(rng.random() < s / n for _ in range(n)) / n)
              for x, (s, n) in cd.items()]
        v = j50_point(rs)
        if v is not None:
            draws.append(v)
    if point is None or len(draws) < 100:
        return None, None, None, len(draws) / BOOT
    draws.sort()
    return (point, draws[int(.025 * len(draws))], draws[int(.975 * len(draws))],
            len(draws) / BOOT)


def counts(data, arm, dn, limit=None):
    """{impulse: (survivors, episodes)} for one arm and direction."""
    out = {}
    for imp, per_arm in data[dn].items():
        ep = per_arm[arm] if limit is None else per_arm[arm][:limit]
        out[imp] = (sum(ep), len(ep))
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    data = load()
    cols = list(ARMS) + [RUDIN_FALL]
    label = {a: n for a, (_, n) in ARMS.items()}
    label[RUDIN_FALL] = "Rudin et al., fall rule"

    for n_ep, cells_out, j50_out in ((None, "three_arm_cells.csv", "three_arm_j50.csv"),
                                     (N_SUB, "three_arm_cells_n100.csv",
                                      "three_arm_j50_n100.csv")):
        # ---- per-cell survival ----
        with (REC / "data" / cells_out).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["direction", "impulse_Ns", "arm", "rule", "survived",
                        "episodes", "rate", "wilson_lo", "wilson_hi"])
            for dn in DIRS:
                for imp in sorted(data[dn]):
                    for arm in cols:
                        s, n = counts(data, arm, dn, n_ep)[imp]
                        lo, hi = wilson(s, n)
                        rule = "legged_gym_fall" if arm == RUDIN_FALL else "z_band"
                        w.writerow([dn, imp, label[arm], rule, s, n,
                                    f"{s/n:.6f}", f"{lo:.6f}", f"{hi:.6f}"])

        # ---- J50 ----
        rng = random.Random(BOOT_SEED)
        rows = []
        for dn in DIRS:
            base = None
            for arm in cols:
                cd = counts(data, arm, dn, n_ep)
                pt, lo, hi, frac = j50_boot(cd, rng)
                if arm == "kim":
                    base = pt
                ratio = (pt / base) if (pt and base) else None
                rows.append([dn, label[arm],
                             "legged_gym_fall" if arm == RUDIN_FALL else "z_band",
                             f"{pt:.2f}" if pt else "",
                             f"{lo:.2f}" if lo else "", f"{hi:.2f}" if hi else "",
                             f"{ratio:.3f}" if ratio else "",
                             "" if pt else censor(cd), f"{frac:.3f}"])
                if n_ep is None and (dn, arm) in PUBLISHED:
                    want = PUBLISHED[(dn, arm)]
                    if pt is None or abs(pt - want) > 0.05:
                        raise SystemExit(
                            f"{dn}/{arm}: J50 {pt} does not reproduce the "
                            f"published {want} in data/j50.csv")
        with (REC / "data" / j50_out).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["direction", "arm", "rule", "j50_Ns", "ci_lo", "ci_hi",
                        "ratio_to_kim", "censored", "boot_valid_frac"])
            w.writerows(rows)
        print(f"wrote data/{cells_out}, data/{j50_out}")

    # ---- per-cell Fisher tests, Rudin vs each other arm, Holm over 42 cells ----
    tests = []
    for other in ("kim", "ours"):
        raw = []
        for dn in DIRS:
            for imp in sorted(data[dn]):
                sr, nr = counts(data, "rudin", dn)[imp]
                so, no = counts(data, other, dn)[imp]
                p = fisher_exact([[sr, nr - sr], [so, no - so]])[1]
                raw.append([other, dn, imp, sr, nr, so, no, p])
        for row, adj in zip(raw, holm([r[-1] for r in raw])):
            tests.append(row + [adj])
    with (REC / "data" / "three_arm_cell_tests.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vs", "direction", "impulse_Ns", "rudin_survived", "rudin_n",
                    "other_survived", "other_n", "fisher_p", "holm_p"])
        for t in tests:
            w.writerow(t[:7] + [f"{t[7]:.3g}", f"{t[8]:.3g}"])
    print("wrote data/three_arm_cell_tests.csv")

    # ---- figure ----
    style = {"kim":       dict(color="#444444", marker="o", ls="-"),
             "ours":      dict(color="#0072B2", marker="s", ls="-"),
             "rudin":     dict(color="#D55E00", marker="^", ls="-"),
             RUDIN_FALL:  dict(color="#D55E00", marker="", ls=":")}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    title = {"fwd": "Forward", "back": "Backward", "left": "Left",
             "right": "Right", "up": "Upward", "down": "Downward"}
    for ax, dn in zip(axes.ravel(), DIRS):
        for arm in cols:
            cd = counts(data, arm, dn)
            xs = sorted(cd)
            ys = [cd[x][0] / cd[x][1] for x in xs]
            # clamped: at a 0/n or n/n cell the Wilson bound and the point
            # estimate coincide to within rounding, which can go negative
            err = [[max(0.0, ys[i] - wilson(*cd[x])[0]) for i, x in enumerate(xs)],
                   [max(0.0, wilson(*cd[x])[1] - ys[i]) for i, x in enumerate(xs)]]
            ax.errorbar(xs, ys, yerr=err, label=label[arm], lw=1.8, ms=4,
                        capsize=2, **style[arm])
        ax.axhline(0.5, color="0.75", lw=0.8, ls=":", zorder=0)
        ax.set_title(title[dn], fontsize=11)
        ax.set_xlabel("impulse (N·s)")
        ax.set_ylim(-0.04, 1.04)
        ax.grid(alpha=0.25, lw=0.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("survival rate")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Survival vs. impulse, three arms, 128 episodes per cell "
                 "(95% Wilson intervals; dotted = legged_gym fall rule)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = REC / "03_results" / "rudin_ladder" / "plots"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "survival_three_arm.png", dpi=200)
    fig.savefig(out / "survival_three_arm.pdf")
    print("wrote 03_results/rudin_ladder/plots/survival_three_arm.{png,pdf}")


if __name__ == "__main__":
    main()
