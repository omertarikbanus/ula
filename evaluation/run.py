#!/usr/bin/env python3
"""
run.py — Single entrypoint for the quadruped evaluation harness.

The ONLY things that vary per run are the disturbance parameters (direction,
magnitude, type, and controller). Everything else is fixed in the default sim
config (simulation.toml for WBIC, envpool.toml for RL); the disturbance is
injected at runtime — no per-cell TOML files.

Usage:
  python3 run.py sweep    --controllers kim,rudin,ours --disturbance velocity \
                          --impulses 0.5,1,1.5,2 --runs 100
  python3 run.py probe    --controllers kim,ours            # quick range-finder
  python3 run.py ablation --controller ours --feature pulse
  python3 run.py inspect  --controller ours --param on_duration --range 0.05,0.4,8
  python3 run.py analyse  --run RUN                      # emit journal CSV tables
  python3 run.py plot                                    # render comparison figures

Run from the HOST (it dispatches WBIC on the host and RL via `docker exec`).
Controllers are always run serially (LogServer UDP 5500 is shared).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ``python3 run.py ...`` is the documented entrypoint, so make the repository
# root importable even when the working directory is ``evaluation/``.  Package
# imports continue to work without this branch.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# simulator_lock.py lives in src/controller (monorepo layout)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "controller"))

from simulator_lock import LockBusyError, SimulatorLock
if __package__:
    from . import checkpoint_screen
    from .core.controllers import is_wbic_spec
else:
    import checkpoint_screen
    from core.controllers import is_wbic_spec

if __package__:
    from .tests import ablation as ablation_test
    from .tests import inspect as inspect_test
    from .tests import random_disturbance as random_test
    from .tests import robustness as robustness_test
    from .tests import sweep as sweep_test
else:
    from tests import ablation as ablation_test
    from tests import inspect as inspect_test
    from tests import random_disturbance as random_test
    from tests import robustness as robustness_test
    from tests import sweep as sweep_test


SIMULATOR_TESTS = frozenset(
    {"sweep", "probe", "modest", "ablation", "inspect", "random", "robustness", "select"})


def _add_probe(p):
    """Probe = a coarse, wide disturbance grid on two directions, few runs."""
    sweep_test.add_args(p)
    # Override defaults for a fast range-finder.
    p.set_defaults(impulses="1,2,4,8,16,32", dirs="fwd,left", runs=5,
                   test_name="probe")


def _add_modest(p):
    """Modest = a legacy force-pulse preview, retained for reproduction.

    Its impulse grid brackets the cliffs in the superseded force-pulse study.
    It is not the final paper protocol; use an explicitly frozen common
    velocity ladder and 100 episodes per cell for final collection.
    """
    sweep_test.add_args(p)
    p.set_defaults(impulses="2,4,6,8,12,16,24", runs=6, test_name="modest")


def _dispatch(args):
    if args.test == "select":
        return checkpoint_screen.run(args)
    if args.test in ("sweep", "probe", "modest"):
        return sweep_test.run(args)
    if args.test == "ablation":
        return ablation_test.run(args)
    if args.test == "inspect":
        return inspect_test.run(args)
    if args.test == "random":
        return random_test.run(args)
    if args.test == "robustness":
        return robustness_test.run(args)
    if args.test == "plot":
        if __package__:
            from . import plot
        else:
            import plot
        return plot.main(["--test", args.run] if args.run else [])
    if args.test == "analyse":
        if __package__:
            from . import journal_metrics
        else:
            import journal_metrics
        argv = []
        if args.run:
            argv += ["--run", args.run]
        if args.expected_runs is not None:
            argv += ["--expected-runs", str(args.expected_runs)]
        argv += ["--draws", str(args.draws), "--seed", str(args.seed)]
        return journal_metrics.main(argv)
    raise ValueError(f"unknown test {args.test!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="run.py", description="Quadruped disturbance-recovery evaluation harness")
    sub = ap.add_subparsers(dest="test", required=True)
    checkpoint_screen.add_args(sub.add_parser("select", help="screen saved checkpoints on six directions"))

    sweep_test.add_args(sub.add_parser("sweep", help="directional disturbance sweep"))
    _add_probe(sub.add_parser("probe", help="quick disturbance-range finder"))
    _add_modest(sub.add_parser("modest", help="legacy force-pulse preview"))
    ablation_test.add_args(sub.add_parser("ablation", help="toggle a feature on/off"))
    inspect_test.add_args(sub.add_parser("inspect", help="scan one parameter"))
    random_test.add_args(sub.add_parser(
        "random", help="RPY under continuous random disturbance (matches training)"))
    robustness_test.add_args(sub.add_parser(
        "robustness", help="held-out friction, sensor-noise, and impulse-duration matrix"))
    p_plot = sub.add_parser("plot", help="render survival figures from results/")
    p_plot.add_argument("--run", default=None,
                        help="results run folder to plot (default: latest)")
    p_analyse = sub.add_parser(
        "analyse", help="emit journal metric CSV tables (no plotting)")
    p_analyse.add_argument("--run", default=None,
                           help="results run folder (default: latest)")
    p_analyse.add_argument("--expected-runs", type=int, default=None)
    p_analyse.add_argument("--draws", type=int, default=1000)
    p_analyse.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)

    if args.test not in SIMULATOR_TESTS:
        return _dispatch(args)

    # The singleton lock exists because WBIC and the serial RL path both bind
    # LogServer UDP 5500. The --survival-only RL path does not: it writes
    # `[logserver] enabled = false` into its config precisely so a pool of envs
    # cannot contend for that port (see core/_rl_eval.py). With no WBIC cell in
    # the run there is nothing left to serialise, and holding the lock only
    # forces evaluations to queue -- which left this 56-core host at load ~7
    # while a 416-cell sweep ran one 32-env process at a time.
    #
    # This became safe to skip only once the per-cell force config stopped
    # going through a fixed-name temp file; concurrent processes used to
    # overwrite each other's settings silently. Do not re-enable parallelism
    # for any path that still writes a shared file.
    controllers = getattr(args, "controllers", "") or ""
    parts = [part.strip() for part in controllers.split(",") if part.strip()]
    wbic_involved = is_wbic_spec(controllers)
    # Parallel workers only make sense when EVERY selected controller is the
    # native WBIC arm: the override gives each worker its own port and CSV
    # path, which an RL cell cannot use. A mix such as `kim,ours` therefore
    # still holds the lock.
    wbic_parallel = (getattr(args, "wbic_workers", 1) > 1 and bool(parts)
                     and all(is_wbic_spec(part) for part in parts))
    if ((getattr(args, "survival_only", False) and not wbic_involved)
            or wbic_parallel):
        return _dispatch(args)

    try:
        with SimulatorLock(
            purpose=f"final evaluation: {args.test}",
            command=tuple(sys.argv if argv is None else ["run.py", *argv]),
        ):
            return _dispatch(args)
    except LockBusyError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
