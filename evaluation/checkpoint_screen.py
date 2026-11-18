"""Screen checkpoints on six directions; never overwrite the baseline fit.

The WBIC baseline fit is part of the analysis record, which lives outside the
checkout: it is `ANALYSIS_DIR/baselines/wbic_20260907/j50.csv` (see
evaluation/README.md for ULA_EVAL_ANALYSIS).
"""
import csv
import json
import re

if __package__:
    from .core import results as R, runner
    from .core.forces import impulse, noforce, DIR_ORDER
else:
    from core import results as R, runner
    from core.forces import impulse, noforce, DIR_ORDER

BASELINE = R.ANALYSIS_DIR / "baselines" / "wbic_20260907" / "j50.csv"
DEFAULT_CANDIDATES = [
    "gamma3_30M=/app/data/gamma3/quadruped_ppo_model_ckpt_30001920.zip",
    "gamma3_40M=/app/data/gamma3/quadruped_ppo_model.zip",
    "gamma5_stage2=/app/data/gamma5_stage2/quadruped_ppo_model.zip",
    "gamma5_8M=/app/data/gamma5_scratch/quadruped_ppo_model_ckpt_8000512.zip",
    "gamma5_12M=/app/data/gamma5_scratch/quadruped_ppo_model_ckpt_12000768.zip",
]


def add_args(parser):
    parser.add_argument("--candidate", action="append", help="NAME=/app/path/model.zip; repeatable")
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--ratios", default="0.5,1,1.25")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")


def crossing_ratio(rungs, baseline):
    """Conservative monotone linear crossing, capped at measured bounds."""
    previous_j, previous_p = 0.0, 1.0
    for j, p in sorted(rungs):
        p = min(previous_p, p)
        if p < 0.5:
            return (previous_j + (j - previous_j) * (previous_p - .5) / (previous_p - p)) / baseline
        previous_j, previous_p = j, p
    return previous_j / baseline  # lower bound, not extrapolated superiority


def run(args):
    baseline = {r["direction"]: float(r["J50_Ns"]) for r in csv.DictReader(BASELINE.open())}
    ratios = sorted(set(float(x) for x in args.ratios.split(",")))
    if not ratios or any(x <= 0 for x in ratios) or args.runs <= 0:
        raise ValueError("ratios and runs must be positive")
    report = {"protocol": "nominal initialization, speed 0.8, random phase, 5.5s recovery",
              "caveat": "Screening estimates; baseline includes speed/pose jitter. Finalists require serial validation.",
              "baseline": str(BASELINE), "seed": args.seed, "candidates": []}
    for candidate in args.candidate or DEFAULT_CANDIDATES:
        name, model = candidate.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("candidate names must contain only letters, digits, underscores or hyphens")
        tag = "rl_" + name
        def cell(spec):
            if not runner.run_cell("X", spec, args.runs, args.run_dir, tag,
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
            return sum(int(r["survived"]) for r in rows) / len(rows)

        control = cell(noforce(seed=args.seed))
        entry = {"name": name, "model": model, "noforce": control, "directions": {}}
        if control == 1.0:
            for direction in DIR_ORDER:
                rungs = []
                for ratio in ratios:
                    j = max(1, round(baseline[direction] * ratio))
                    rungs.append((j, cell(impulse(j, direction, seed=args.seed))))
                entry["directions"][direction] = {"rungs": rungs,
                    "screen_J50_ratio": crossing_ratio(rungs, baseline[direction]),
                    "censored_above": all(p >= .5 for _, p in rungs),
                    "censored_below": rungs[0][1] < .5}
            scores = [d["screen_J50_ratio"] for d in entry["directions"].values()]
            entry.update(worst_ratio=min(scores), mean_ratio=sum(scores) / len(scores))
        else:
            entry.update(worst_ratio=0.0, mean_ratio=0.0, rejected="noforce failure")
        report["candidates"].append(entry)
        ranking = sorted(report["candidates"], key=lambda x: (x["worst_ratio"], x["mean_ratio"]), reverse=True)
        report["selected"] = ranking[0]["name"] if ranking[0]["worst_ratio"] > 0 else None
        dest = R.RESULTS_DIR / args.run_dir / "selection.json"
        dest.write_text(json.dumps(report, indent=2) + "\n")
        print(f"SCREEN {name}: noforce={control:.0%} worst ratio={entry['worst_ratio']:.3f}; leader={report['selected']}", flush=True)
