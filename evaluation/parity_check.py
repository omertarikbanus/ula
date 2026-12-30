#!/usr/bin/env python3
"""parity_check.py — verify both pipelines resolved the same shared parameters.

The static test (tests/test_parameter_parity.py) checks what the config files
declare. This checks what the two runtimes actually loaded, which is the defect
class that motivated it: the RL pipeline used to load only envpool.toml, so
every WBIC gain silently fell back to a compiled default.

Usage:
    python3 evaluation/parity_check.py                  # run both, compare
    python3 evaluation/parity_check.py --baseline a.log --proposed b.log
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

QUADCONTROL_DIR = Path(__file__).resolve().parent.parent / "src" / "controller"
CONTAINER = os.environ.get("CONTAINER_NAME", "ula-dev")

# Paths inside the container, where the workspace is mounted at /app.
# Both runtimes keep the PARITY dump off unless this is set, so it costs
# nothing in normal runs or training.
PARITY_ENV = "QUADCONTROL_PARITY_DUMP"

RL_WORKDIR = "/app/src/controller"
RL_SIM_CONFIG = "/app/src/controller/config/robots/sim/envpool.toml"

PARITY_RE = re.compile(r"^PARITY\s+([A-Za-z0-9_]+)=(.*)$")

# Must be identical in both pipelines. A difference here is a defect.
SHARED_KEYS = [
    "max_torque",
    "contact_mu",
    "body_height",
    "Kp_body", "Kd_body",
    "Kp_ori", "Kd_ori",
    "Kp_foot", "Kd_foot",
    "Kp_joint", "Kd_joint",
    "step_period_us",
]

# Reported side by side, never a failure. See the parity spec's classification.
SEPARABLE_KEYS = [
    "floating_base_weight",
    "control_mode",
]


def parse_parity_lines(text: str) -> Dict[str, str]:
    """Extract `PARITY key=value` lines from a runtime's stdout."""
    found: Dict[str, str] = {}
    for line in text.splitlines():
        match = PARITY_RE.match(line.strip())
        if match:
            found[match.group(1)] = match.group(2).strip()
    return found


def compare(baseline: Dict[str, str], proposed: Dict[str, str]) -> List[str]:
    """Return one message per SHARED mismatch. Empty means parity holds."""
    problems: List[str] = []
    for key in SHARED_KEYS:
        in_baseline = baseline.get(key)
        in_proposed = proposed.get(key)
        if in_baseline is None and in_proposed is None:
            continue
        if in_baseline is None or in_proposed is None:
            problems.append(
                f"{key}: baseline={in_baseline!r} proposed={in_proposed!r} "
                f"(one pipeline did not report it)"
            )
        elif in_baseline != in_proposed:
            problems.append(
                f"{key}: baseline={in_baseline} proposed={in_proposed}"
            )
    return problems


def report_separable(baseline: Dict[str, str], proposed: Dict[str, str]) -> None:
    for key in SEPARABLE_KEYS:
        left, right = baseline.get(key, "-"), proposed.get(key, "-")
        marker = "  " if left == right else "* "
        print(f"  {marker}{key}: baseline={left} proposed={right}")


def _run_baseline() -> str:
    """One no-force episode on the host binary; returns its combined output."""
    override = 'external_force_enable = false\n'
    proc = subprocess.run(
        ["./sim.sh", "-c", override],
        cwd=str(QUADCONTROL_DIR / "bin"),
        env={**os.environ, PARITY_ENV: "1"},
        capture_output=True, timeout=120,
    )
    return proc.stdout.decode(errors="replace") + proc.stderr.decode(errors="replace")


def _run_proposed() -> str:
    """Start the RL runtime in the container; returns its combined output.

    Constructing the env is enough -- both pipelines print their PARITY block at
    startup, before any stepping -- so no policy, episode or evaluation harness
    is involved. Runs from RL_WORKDIR because /app would shadow the
    installed envpool package.
    """
    program = (
        "import envpool, ula_envs; "
        f"envpool.make_gymnasium('QuadrupedWBC-v0', num_envs=1, "
        f"sim_config_path='{RL_SIM_CONFIG}').reset()"
    )
    proc = subprocess.run(
        ["docker", "exec", "-w", RL_WORKDIR, "-e", f"{PARITY_ENV}=1",
         CONTAINER, "python3", "-c", program],
        capture_output=True, timeout=300,
    )
    return proc.stdout.decode(errors="replace") + proc.stderr.decode(errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path,
                        help="read baseline output from a file instead of running it")
    parser.add_argument("--proposed", type=Path,
                        help="read proposed output from a file instead of running it")
    args = parser.parse_args()

    baseline_text = (args.baseline.read_text() if args.baseline else _run_baseline())
    proposed_text = (args.proposed.read_text() if args.proposed else _run_proposed())

    baseline = parse_parity_lines(baseline_text)
    proposed = parse_parity_lines(proposed_text)

    if not baseline or not proposed:
        print("error: one pipeline emitted no PARITY lines; is the build current?",
              file=sys.stderr)
        return 2

    problems = compare(baseline, proposed)
    print("separable parameters (informational):")
    report_separable(baseline, proposed)

    if problems:
        print("\nPARITY FAILED — shared parameters differ:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    print(f"\nparity OK — {len(SHARED_KEYS)} shared parameters match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
