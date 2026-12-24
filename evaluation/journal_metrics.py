#!/usr/bin/env python3
"""Build journal-ready metric tables from an evaluation run (no plotting).

Outputs two tidy CSV files under ``$ULA_EVAL_ANALYSIS/<run>/`` (default
``data/evaluation/analysis/<run>/``):

* ``journal_episode_metrics.csv``: one row per evaluated episode.
* ``journal_metrics_long.csv``: one row per controller/cell/metric with a
  mean, standard deviation, median, and 95% interval.

Survival receives a Wilson binomial interval. Continuous quantities receive a
seeded episode bootstrap interval for the mean. Incomplete cells are excluded
and recorded in ``journal_protocol.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import statistics
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repository root

from evaluation.core import metrics as M  # noqa: E402
from evaluation.core import results as R  # noqa: E402


ANALYSIS_DIR = R.ANALYSIS_DIR
# Two disturbance protocols share this harness and their magnitudes are NOT
# interchangeable: `Ns` is an impulse from the legacy 0.2 s force pulse, `mps`
# is an instantaneous base-velocity change. The protocol in docs/paper.md forbids mixing
# them, so the unit is captured and carried through to the output rather than
# both landing in one column.
CELL_RE = re.compile(
    r"^(?:(noforce)|(random_disturbance)|([a-z]+)_(\d+(?:p\d+)?)(Ns|mps))$"
)
DERIVED_KEYS = [
    "recovery_energy_excess_abs_J",
    "recovery_energy_excess_positive_J",
    # peak_roll/pitch/yaw (core/metrics.py) are SIGNED deviations, so a
    # push direction that's symmetric across episodes (e.g. random-mode's
    # independently-signed per-axis draws) washes the aggregate mean toward
    # zero with a misleadingly wide CI. These magnitudes answer "how far did
    # it tip" regardless of which way.
    "peak_roll_abs",
    "peak_pitch_abs",
    "peak_yaw_abs",
]
REPORT_KEYS = list(M.METRIC_KEYS) + list(M.RL_ACTION_KEYS) + DERIVED_KEYS


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def _cell_identity(name: str):
    match = CELL_RE.match(name)
    if not match:
        return None
    if match.group(1):
        return "noforce", "noforce", float("nan"), ""
    if match.group(2):
        # A sustained train of independently-random per-axis pushes (see
        # core/forces.py's mode="random"), not a single isolated impulse --
        # kept as its own condition rather than folded into "disturbance" so
        # it is never accidentally averaged into the impulse-sweep stats.
        return "random_disturbance", "random_disturbance", float("nan"), ""
    direction = match.group(3)
    magnitude = float(match.group(4).replace("p", "."))
    return "disturbance", direction, magnitude, match.group(5)


def _summary_files(run: str):
    base = R.RESULTS_DIR / run
    for path in sorted(base.glob("*/*/summary.csv")):
        identity = _cell_identity(path.parent.name)
        if identity:
            yield path, path.parent.parent.name, identity


def load_episodes(run: str, expected_runs: int | None = None):
    raw = []
    counts = Counter()
    for path, controller, identity in _summary_files(run):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        counts[len(rows)] += 1
        raw.append((path, controller, identity, rows))

    if not raw:
        raise RuntimeError(f"no summary.csv files found under results/{run}")
    if expected_runs is None:
        expected_runs = max(counts)

    complete = []
    excluded = []
    for path, controller, identity, rows in raw:
        if len(rows) != expected_runs:
            excluded.append({
                "controller": controller,
                "cell": path.parent.name,
                "rows": len(rows),
                "expected_rows": expected_runs,
                "reason": "incomplete_rows",
            })
            continue
        complete.append((path, controller, identity, rows))

    controllers = sorted({controller for _, controller, _, _ in raw})
    if len(controllers) > 1:
        cells_by_controller = {
            controller: {path.parent.name for path, tag, _, _ in complete
                         if tag == controller}
            for controller in controllers
        }
        common_cells = set.intersection(*cells_by_controller.values())
    else:
        common_cells = {path.parent.name for path, _, _, _ in complete}

    episodes = []
    for path, controller, identity, rows in complete:
        if path.parent.name not in common_cells:
            excluded.append({
                "controller": controller,
                "cell": path.parent.name,
                "rows": len(rows),
                "expected_rows": expected_runs,
                "reason": "unmatched_comparison_cell",
            })
            continue
        condition, direction, magnitude, unit = identity
        index_name = "episode" if "episode" in rows[0] else "run"
        for row in rows:
            record = {
                "controller": controller,
                "cell": path.parent.name,
                "condition": condition,
                "direction": direction,
                # Only the column matching this cell's protocol is populated,
                # so an m/s magnitude can never be read as an N.s impulse.
                "impulse_Ns": magnitude if unit == "Ns" else float("nan"),
                "magnitude_mps": magnitude if unit == "mps" else float("nan"),
                "magnitude": magnitude,
                "magnitude_unit": unit,
                "episode": row.get(index_name, ""),
            }
            for key in REPORT_KEYS:
                record[key] = _number(row.get(key))
            episodes.append(record)
    return episodes, expected_runs, excluded


def add_abs_peaks(episodes):
    """|peak_roll|/|peak_pitch|/|peak_yaw| -- see DERIVED_KEYS for why."""
    for row in episodes:
        for axis in ("roll", "pitch", "yaw"):
            value = row.get(f"peak_{axis}", float("nan"))
            row[f"peak_{axis}_abs"] = abs(value) if math.isfinite(value) else float("nan")


def add_recovery_energy(episodes):
    """Subtract matched noforce mean power over each episode's score window."""
    baseline = {}
    by_controller = defaultdict(list)
    for row in episodes:
        if row["condition"] == "noforce":
            by_controller[row["controller"]].append(row)
    for controller, rows in by_controller.items():
        abs_power = [row["mech_power_abs_mean_W"] for row in rows
                     if math.isfinite(row["mech_power_abs_mean_W"])]
        pos_power = [row["mech_power_positive_mean_W"] for row in rows
                     if math.isfinite(row["mech_power_positive_mean_W"])]
        if abs_power and pos_power:
            baseline[controller] = (
                statistics.mean(abs_power), statistics.mean(pos_power)
            )

    for row in episodes:
        row["recovery_energy_excess_abs_J"] = float("nan")
        row["recovery_energy_excess_positive_J"] = float("nan")
        powers = baseline.get(row["controller"])
        duration = row["metric_window_duration_s"]
        if (row["condition"] != "disturbance" or powers is None
                or not math.isfinite(duration)):
            continue
        if math.isfinite(row["mech_energy_abs_J"]):
            row["recovery_energy_excess_abs_J"] = (
                row["mech_energy_abs_J"] - powers[0] * duration
            )
        if math.isfinite(row["mech_energy_positive_J"]):
            row["recovery_energy_excess_positive_J"] = (
                row["mech_energy_positive_J"] - powers[1] * duration
            )
    return baseline


def _quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _wilson(successes: int, trials: int):
    if trials == 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    spread = z * math.sqrt(
        p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return max(0.0, center - spread), min(1.0, center + spread)


def _bootstrap_mean(values, draws: int, rng: random.Random):
    if len(values) < 2 or draws <= 0:
        return float("nan"), float("nan")
    means = [statistics.mean(rng.choices(values, k=len(values)))
             for _ in range(draws)]
    return _quantile(means, 0.025), _quantile(means, 0.975)


def aggregate(episodes, draws: int, seed: int):
    grouped = defaultdict(list)
    for row in episodes:
        key = (row["controller"], row["cell"], row["condition"],
               row["direction"], row["magnitude"], row["magnitude_unit"])
        grouped[key].append(row)

    rng = random.Random(seed)
    output = []
    for identity, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        controller, cell, condition, direction, magnitude, unit = identity
        for metric in REPORT_KEYS:
            values = [row[metric] for row in rows
                      if math.isfinite(row.get(metric, float("nan")))]
            if not values:
                continue
            if metric == "survived":
                lo, hi = _wilson(round(sum(values)), len(values))
            else:
                lo, hi = _bootstrap_mean(values, draws, rng)
            output.append({
                "controller": controller,
                "cell": cell,
                "condition": condition,
                "direction": direction,
                "impulse_Ns": magnitude if unit == "Ns" else float("nan"),
                "magnitude_mps": magnitude if unit == "mps" else float("nan"),
                "magnitude": magnitude,
                "magnitude_unit": unit,
                "metric": metric,
                "n": len(values),
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values) if len(values) > 1 else float("nan"),
                "median": statistics.median(values),
                "ci95_lo": lo,
                "ci95_hi": hi,
            })
    return output


def _write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None,
                        help="results run folder (default: latest)")
    parser.add_argument("--expected-runs", type=int, default=None,
                        help="required rows per cell (default: largest cell)")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    run = args.run or R.latest_run()
    if not run:
        raise SystemExit("no evaluation result runs found")

    episodes, expected_runs, excluded = load_episodes(run, args.expected_runs)
    add_abs_peaks(episodes)
    baseline = add_recovery_energy(episodes)
    summaries = aggregate(episodes, args.draws, args.seed)
    output = ANALYSIS_DIR / run
    episode_fields = [
        "controller", "cell", "condition", "direction", "impulse_Ns",
        "magnitude_mps", "magnitude", "magnitude_unit", "episode",
        *REPORT_KEYS,
    ]
    summary_fields = [
        "controller", "cell", "condition", "direction", "impulse_Ns",
        "magnitude_mps", "magnitude", "magnitude_unit", "metric",
        "n", "mean", "sd", "median", "ci95_lo", "ci95_hi",
    ]
    episode_path = output / "journal_episode_metrics.csv"
    summary_path = output / "journal_metrics_long.csv"
    _write_csv(episode_path, episodes, episode_fields)
    _write_csv(summary_path, summaries, summary_fields)
    protocol = {
        "run": run,
        "expected_runs_per_cell": expected_runs,
        "episode_rows": len(episodes),
        "excluded_incomplete_cells": excluded,
        "robot_mass_kg": M.ROBOT_MASS_KG,
        "gravity_m_s2": M.GRAVITY_M_S2,
        "torque_limit_abad_Nm": M.TORQUE_LIMIT_NM[0],
        "torque_limit_hip_Nm": M.TORQUE_LIMIT_NM[1],
        "torque_limit_knee_Nm": M.TORQUE_LIMIT_NM[2],
        "minimum_cot_distance_m": M.MIN_COT_DISTANCE_M,
        "position_settling_tolerance_m": M.POSITION_SETTLE_TOL_M,
        "orientation_settling_tolerance_rad": M.ORIENTATION_SETTLE_TOL_RAD,
        "recovery_energy_baseline_power_W": {
            controller: {"absolute": values[0], "positive": values[1]}
            for controller, values in baseline.items()
        },
        "bootstrap_draws": args.draws,
        "bootstrap_seed": args.seed,
        "notes": [
            "CoT is mechanical, not electrical.",
            "CoT should be reported from noforce cells; disturbed cells retain it only for audit.",
            "Recovery energy is disturbance-window energy minus matched noforce mean power times duration.",
        ],
    }
    protocol_path = output / "journal_protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"[analyse] episodes={len(episodes)} aggregates={len(summaries)}")
    print(f"[analyse] excluded incomplete cells={len(excluded)}")
    print(f"[analyse] wrote {episode_path}")
    print(f"[analyse] wrote {summary_path}")
    print(f"[analyse] wrote {protocol_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
