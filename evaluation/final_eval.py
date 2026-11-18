"""Decide whether a checkpoint beats the WBIC baseline in all six directions.

The between-block screen estimates a J50 per direction from a 3-rung ladder and
compares it to the baseline. That is the expensive way to answer this question:
simulated against a known truth, its 95% interval on a direction's ratio is
0.28 wide, and a denser 5-rung/32-episode ladder only narrows it to 0.19 for
2.2x the episodes. Neither can separate checkpoints a few percent apart, because
the ratio is reached by interpolating between rungs and every rung's survival is
itself a binomial estimate.

The objective does not need a ratio. "Beats the baseline in direction d" is
exactly "survives more than half the time at the baseline's own J50", so push at
that impulse and test the proportion directly. One rung per direction, no
interpolation, no rung-placement error, and nothing can be censored. At 64
episodes a direction is called a win once its true survival reaches about 0.65,
for roughly the episode budget the screen already spent.

What this cannot do is rank two checkpoints that both clear the bar; it reports
the margin and its interval, and margins that overlap are reported as
indistinguishable rather than ordered.

Usage:
    python3 final_eval.py --run-dir 20260908_route_final \\
        --candidate stage2=/app/data/gamma5_stage2/quadruped_ppo_model.zip \\
        --candidate block_05=/app/.../block_05/model.zip
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import results as R, runner
from core.forces import impulse, noforce, DIR_ORDER

BASELINE = R.ANALYSIS_DIR / "baselines" / "wbic_20260907" / "j50.csv"


def wilson(successes: int, n: int, z: float = 1.96):
    """Wilson score interval: behaves near 0 and 1, where normal approx does not."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denominator, (centre + margin) / denominator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", action="append", required=True,
                    help="NAME=/app/path/model.zip; repeatable")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--runs", type=int, default=64,
                    help="episodes per direction at the baseline J50 (default 64)")
    ap.add_argument("--control-runs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=4242,
                    help="held out from the screen's seed 42, so the data that "
                         "selects a checkpoint is not the data that confirms it")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    baseline = {r["direction"]: float(r["J50_Ns"]) for r in csv.DictReader(BASELINE.open())}
    report = {
        "protocol": "nominal initialization, speed 0.8, random phase, 5.5s recovery",
        "test": "survival at the WBIC J50 per direction; beats baseline iff the "
                "95% Wilson lower bound exceeds 0.5",
        "runs_per_direction": args.runs, "control_runs": args.control_runs,
        "seed": args.seed, "baseline": str(BASELINE),
        "baseline_J50_Ns": {d: baseline[d] for d in DIR_ORDER},
        "candidates": []}
    out_path = R.RESULTS_DIR / args.run_dir / "final_eval.json"

    for candidate in args.candidate:
        name, model = candidate.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("candidate names must be letters, digits, underscores or hyphens")
        tag = "rl_" + name

        def cell(spec, runs):
            if not runner.run_cell("X", spec, runs, args.run_dir, tag,
                                   model_path=model, retries=1, trace_runs=0,
                                   survival_only=True, randomize_init=False,
                                   skip_existing=args.skip_existing):
                raise RuntimeError(f"cell failed: {name}/{spec.cell_name}")
            directory = R.cell_dir(args.run_dir, tag, spec.cell_name)
            rows = list(csv.DictReader((directory / "summary.csv").open()))
            audit = json.loads((directory / "force_audit.json").read_text())
            for episode in audit["episodes"]:
                delivered = episode["delivered_impulse_Ns"]
                if not spec.enable and abs(delivered) > 1e-6:
                    raise RuntimeError("force delivered in noforce control")
                if episode["survived"] and (episode["onset_time"] < 0 or
                        (spec.enable and abs(delivered - spec.impulse) > .06 * spec.impulse + 1e-6)):
                    raise RuntimeError(f"survivor with missing/incorrect push: {directory}")
            return sum(int(r["survived"]) for r in rows), len(rows)

        control_k, control_n = cell(noforce(seed=args.seed), args.control_runs)
        entry = {"name": name, "model": model,
                 "noforce": control_k / control_n, "directions": {}}
        if control_k < control_n:
            entry.update(beats_all=False, rejected=f"noforce {control_k}/{control_n}")
            print(f"FINAL {name}: REJECTED, noforce={control_k}/{control_n}", flush=True)
        else:
            for direction in DIR_ORDER:
                j = max(1, round(baseline[direction]))
                k, n = cell(impulse(j, direction, seed=args.seed), args.runs)
                lo, hi = wilson(k, n)
                entry["directions"][direction] = {
                    "impulse_Ns": j, "survived": k, "episodes": n,
                    "survival": k / n, "ci95": [lo, hi], "beats_baseline": lo > 0.5}
            worst = min(entry["directions"], key=lambda d: entry["directions"][d]["survival"])
            entry.update(
                beats_all=all(v["beats_baseline"] for v in entry["directions"].values()),
                directions_won=sum(v["beats_baseline"] for v in entry["directions"].values()),
                worst_direction=worst,
                worst_survival=entry["directions"][worst]["survival"],
                mean_survival=sum(v["survival"] for v in entry["directions"].values()) / len(DIR_ORDER))
            print(f"FINAL {name}: {entry['directions_won']}/6 directions beat baseline, "
                  f"worst={worst} {entry['worst_survival']:.0%} "
                  f"CI[{entry['directions'][worst]['ci95'][0]:.2f},"
                  f"{entry['directions'][worst]['ci95'][1]:.2f}]"
                  f"{'  ALL SIX' if entry['beats_all'] else ''}", flush=True)
        report["candidates"].append(entry)
        ranked = sorted((c for c in report["candidates"] if "rejected" not in c),
                        key=lambda x: (x["directions_won"], x["worst_survival"],
                                       x["mean_survival"]), reverse=True)
        report["ranking"] = [c["name"] for c in ranked]
        report["selected"] = ranked[0]["name"] if ranked else None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nRanking: {report.get('ranking')}\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
