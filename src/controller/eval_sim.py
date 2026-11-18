#!/usr/bin/env python3
"""Minimal sim evaluator using log-based fall detection."""

import argparse
import csv
import math
import shlex
import statistics
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

LOW_Z_BOUND = 0.20
HIGH_Z_BOUND = 0.75
Z_COLUMN = "MdlStateEstimator_p[2]"
TIME_COLUMN = "time"
# Ignore startup transients where the body may begin below healthy height.
STARTUP_IGNORE_SEC = 2.0
KNOWN_FAIL_REASONS = ("low_z", "high_z", "missing_log", "bad_data")


@dataclass
class RunResult:
    run_id: int
    status: str
    min_z: Optional[float]
    max_z: Optional[float]
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ./sim.sh repeatedly and evaluate failures from logs.csv."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Number of runs (default: 20).",
    )
    parser.add_argument(
        "--sim-cmd",
        type=str,
        default="./sim.sh ",
        help='Simulation command to execute from src/controller/bin (default: "./sim.sh").',
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/eval/sim_eval_results.csv",
        help="Output CSV path for per-run results (default: sim_eval_results.csv).",
    )
    return parser.parse_args()


def analyze_log(log_path: Path) -> tuple[str, Optional[float], Optional[float], str]:
    if not log_path.exists() or log_path.stat().st_size == 0:
        return "fail", None, None, "missing_log"

    with log_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or Z_COLUMN not in reader.fieldnames:
            return "fail", None, None, "bad_data"

        min_z: Optional[float] = None
        max_z: Optional[float] = None
        row_count = 0

        used_rows = 0
        for row in reader:
            row_count += 1

            raw_time = row.get(TIME_COLUMN)
            try:
                t = float(raw_time) if raw_time is not None else 0.0
            except (TypeError, ValueError):
                return "fail", min_z, max_z, "bad_data"
            if not math.isfinite(t):
                return "fail", min_z, max_z, "bad_data"
            if t < STARTUP_IGNORE_SEC:
                continue

            raw = row.get(Z_COLUMN)
            try:
                z = float(raw)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return "fail", min_z, max_z, "bad_data"

            if not math.isfinite(z):
                return "fail", min_z, max_z, "bad_data"

            used_rows += 1
            min_z = z if min_z is None else min(min_z, z)
            max_z = z if max_z is None else max(max_z, z)

            if z <= LOW_Z_BOUND:
                return "fail", min_z, max_z, "low_z"
            if z >= HIGH_Z_BOUND:
                return "fail", min_z, max_z, "high_z"

        if row_count == 0:
            return "fail", None, None, "missing_log"
        if used_rows == 0:
            return "fail", None, None, "missing_log"

    return "pass", min_z, max_z, "ok"


def run_sim(sim_cmd: str, run_dir: Path) -> None:
    cmd = shlex.split(sim_cmd)
    if not cmd:
        raise ValueError("sim command is empty")
    subprocess.run(cmd, cwd=run_dir, check=False)


def fmt_stat(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6f}"


def main() -> None:
    args = parse_args()
    if args.runs <= 0:
        raise ValueError("--runs must be > 0")

    repo_root = Path(__file__).resolve().parent
    bin_dir = repo_root / "bin"
    log_path = repo_root / "data" / "current" / "logs.csv"
    out_path = Path(args.out).expanduser().resolve()

    if not bin_dir.exists():
        raise FileNotFoundError(f"bin directory not found: {bin_dir}")

    results: list[RunResult] = []

    print(f"Running {args.runs} simulation runs")
    print(f"Command: {args.sim_cmd}")
    print(f"Log path: {log_path}")

    for run_id in range(1, args.runs + 1):
        print(f"[{run_id}/{args.runs}] running sim...")

        if log_path.exists():
            log_path.unlink()

        run_sim(args.sim_cmd, bin_dir)

        status, min_z, max_z, reason = analyze_log(log_path)
        result = RunResult(run_id, status, min_z, max_z, reason)

        results.append(result)
        print(
            f"[{run_id}/{args.runs}] {result.status.upper()} "
            f"(reason={result.reason}, min_z={fmt_stat(result.min_z)}, max_z={fmt_stat(result.max_z)})"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", "status", "min_z", "max_z", "reason"])
        for r in results:
            writer.writerow(
                [
                    r.run_id,
                    r.status,
                    "" if r.min_z is None else f"{r.min_z:.9g}",
                    "" if r.max_z is None else f"{r.max_z:.9g}",
                    r.reason,
                ]
            )

    total = len(results)
    passes = sum(1 for r in results if r.status == "pass")
    fails = total - passes
    fail_rate = (fails / total) * 100.0

    reason_counts = Counter(r.reason for r in results if r.status == "fail")
    for reason in KNOWN_FAIL_REASONS:
        reason_counts.setdefault(reason, 0)

    min_z_values = [r.min_z for r in results if r.min_z is not None]
    max_z_values = [r.max_z for r in results if r.max_z is not None]

    print("\n=== Summary ===")
    print(f"total_runs: {total}")
    print(f"passes: {passes}")
    print(f"fails: {fails}")
    print(f"fail_rate: {fail_rate:.2f}%")
    print("fail_reasons:")
    for reason in KNOWN_FAIL_REASONS:
        print(f"  {reason}: {reason_counts[reason]}")

    if min_z_values:
        print(
            "min_z stats: "
            f"min={min(min_z_values):.6f}, "
            f"mean={statistics.mean(min_z_values):.6f}, "
            f"max={max(min_z_values):.6f}"
        )
    else:
        print("min_z stats: n/a")

    if max_z_values:
        print(
            "max_z stats: "
            f"min={min(max_z_values):.6f}, "
            f"mean={statistics.mean(max_z_values):.6f}, "
            f"max={max(max_z_values):.6f}"
        )
    else:
        print("max_z stats: n/a")

    print(f"\nSaved run table to: {out_path}")


if __name__ == "__main__":
    main()
