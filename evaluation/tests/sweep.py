#!/usr/bin/env python3
"""
sweep.py — Directional impulse sweep (the RA-L 3-way deliverable).

Grid: controllers × directions × impulse magnitudes (N·s), plus a noforce cell.
Each cell = `runs` episodes; writes results/<test>/<controller_tag>/<cell>/summary.csv.

Controllers are run SERIALLY (WBIC and RL both bind LogServer UDP 5500).
"""

from __future__ import annotations

import datetime as _dt
import re

if __package__ and __package__.startswith("evaluation."):
    from ..core import results as R
    from ..core import runner
    from ..core.controllers import Controller, resolve_controllers
    from ..core.forces import (DEFAULT_FRAME, DIR_ORDER, FORCE_FRAMES,
                               impulse, noforce)
else:
    from core import results as R
    from core import runner
    from core.controllers import Controller, resolve_controllers
    from core.forces import (DEFAULT_FRAME, DIR_ORDER, FORCE_FRAMES,
                             impulse, noforce, velocity_kick)


# Force ladder, unchanged.
DEFAULT_IMPULSES_NS = "1,2,3,4,6,8,10,12,15,20"

# Velocity ladder: 0.5 .. 5.0 m/s in 0.5 steps. Measured 2026-09-12 at n=1 on
# both the kim and ours arms, EVERY direction is at zero survival from 5.0 m/s
# (last survivor: down at 4.5), so rungs above it carry no information and at
# 100 runs would cost ~7,800 episodes -- about a day of baseline time -- for a
# uniformly zero row. 5.0 is retained as the saturation anchor.
DEFAULT_KICKS_MPS = "0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0"


def add_args(p):
    p.add_argument("--controllers", default="kim,ours",
                   help="comma list of controller keys: kim,rudin,ours")
    p.add_argument("--dirs", default=",".join(DIR_ORDER),
                   help="comma list of directions")
    p.add_argument("--impulses", default=None,
                   help="comma list of magnitudes; N·s for --disturbance force, "
                        "m/s for velocity. Default depends on the disturbance: "
                        f"force {DEFAULT_IMPULSES_NS}, velocity {DEFAULT_KICKS_MPS}")
    p.add_argument("--disturbance", default="force",
                   choices=("force", "velocity"),
                   help="force: sweep impulse in N·s. velocity: sweep an "
                        "instantaneous base-velocity kick in m/s, in which "
                        "case --impulses is read as m/s")
    p.add_argument("--push-semantics", default="add", choices=("set", "add"),
                   help="velocity only: set overwrites base x/y velocity "
                        "(legged_gym); add superposes it on the current gait")
    p.add_argument("--runs", type=int, default=25)
    p.add_argument("--seed", type=int, default=42,
                   help="force RNG seed; use a fresh seed for held-out confirmation")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--trace-runs", type=int, default=3,
                   help="archive a subset timeseries for the first N runs/cell")
    p.add_argument("--wbic-workers", type=int, default=1,
                   help="Kim/WBIC only: concurrent isolated simulator instances")
    p.add_argument("--wbic-port-base", type=int, default=5600,
                   help="first LogServer UDP port for --wbic-workers")
    p.add_argument("--onset-phase", type=float, default=None,
                   help="pin the force onset to one gait phase in [0,1) "
                        "instead of drawing it per episode")
    p.add_argument("--force-frame", choices=FORCE_FRAMES, default=DEFAULT_FRAME,
                   help=f"coordinate frame for force vectors "
                        f"(default: {DEFAULT_FRAME})")
    p.add_argument("--no-randomize-init", action="store_true",
                   help="replay one deterministic trajectory per cell instead "
                        "of perturbing the initial state per run")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--test-name", default="sweep",
                   help="run title; the results folder is <YYYYmmdd-HHMMSS>_<title>")
    p.add_argument("--title", default=None,
                   help="alias for --test-name (the run folder title)")
    p.add_argument("--run-dir", default=None,
                   help="use this exact results folder name (skips the timestamp)")
    p.add_argument("--rl-model-rudin", default=None,
                   help="override the Rudin end-to-end RL model path (container)")
    p.add_argument("--rl-model-ours", default=None,
                   help="override the RL+WBIC model path (container); also the generic slot for ad hoc checkpoints")
    p.add_argument("--candidate", action="append", default=None, metavar="NAME=PATH",
                   help="add an arbitrary RL checkpoint as NAME (repeatable); "
                        "results land in rl_<NAME>/. Mirrors checkpoint_screen's "
                        "flag, so a model needs no entry in controllers.py to be "
                        "put on a ladder.")
    p.add_argument("--no-noforce", action="store_true",
                   help="skip the noforce baseline cell")
    p.add_argument("--run-past-unhealthy", action="store_true",
                   help="RL cells only, diagnostic: do not end the episode when "
                        "z leaves the health band, so traces show whether the "
                        "robot recovered or kept falling (WBIC logs always run "
                        "the full window). Survival scoring is unchanged.")
    p.add_argument("--survival-only", action="store_true",
                   help="RL cells only: run all --runs episodes at once in one "
                        "vectorised env and record survival alone. Much faster; "
                        "produces no traces and no journal metrics, and skips "
                        "left/right mirror validation (which needs the pre-push "
                        "fingerprint from the logs). For J50 and checkpoint "
                        "probes, not for the tracking/torque/CoT tables.")
    p.add_argument("--action-ablation", default="none",
                   choices=("none", "zero_action", "zero_grf", "no_velocity",
                            "no_footsteps", "fixed_height", "fixed_gait"),
                   help="RL cells only: force one action channel group to its "
                        "neutral value at inference (core/_rl_eval.py's "
                        "apply_action_ablation). Default 'none' is inert. Use "
                        "the SAME mode a checkpoint was trained with when "
                        "evaluating a training-time-ablated model, so the "
                        "untrained channel's arbitrary output never reaches "
                        "the simulator.")


def _run_folder(args) -> str:
    """<YYYYmmdd-HHMMSS>_<title> — one timestamped folder per test invocation."""
    if getattr(args, "run_dir", None):
        return args.run_dir
    title = getattr(args, "title", None) or getattr(args, "test_name", None) or "sweep"
    title = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip("-") or "sweep"
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{title}"


def _verify_lateral_pairs(test, controller, impulses, dirs, frame,
                          disturbance="force", semantics="set"):
    """Require every left/right run pair to start from the same pre-push state.

    Left and right draw the same onset gait phase from the same seed, so the
    pair is valid when the two pre-push states are IDENTICAL.
    """
    failures: list[str] = []
    if not {"left", "right"}.issubset(dirs):
        return failures
    index_col = "episode" if controller.kind == "rl" else "run"
    # Build the cell names with the SAME constructor the sweep used. Hardcoding
    # impulse() here made a velocity sweep look for `left_02Ns` while the cells
    # on disk were `left_2mps`, so every pair check failed against directories
    # that do not exist.
    def _spec(mag, d):
        if disturbance == "velocity":
            return velocity_kick(mag, d, frame=frame, semantics=semantics)
        return impulse(mag, d, frame=frame)

    unit = "m/s" if disturbance == "velocity" else "N·s"
    for magnitude in impulses:
        left_cell = _spec(magnitude, "left").cell_name
        right_cell = _spec(magnitude, "right").cell_name
        report = R.prepush_pair_report(
            R.summary_path(test, controller.tag, left_cell),
            R.summary_path(test, controller.tag, right_cell),
            index_col=index_col,
        )
        suffix = left_cell.removeprefix("left_")
        report_path = (R.RESULTS_DIR / test / controller.tag /
                       f"mirror_pair_left_right_{suffix}.json")
        R.write_prepush_pair_report(report_path, report)
        if not report["valid"]:
            # Report and keep going. This validates data that is already on
            # disk, so aborting here cannot prevent a bad cell -- it only
            # discards the hours of unrelated cells still queued behind it.
            # Collected failures are raised once the sweep has finished.
            failures.append(f"{controller.tag} {magnitude:g} {unit} -> {report_path}")
            print(f"[pair-check] FAILED {controller.tag} left/right "
                  f"{magnitude:g} {unit}; see {report_path}")
            continue
        print(f"[pair-check] {controller.tag} left/right {magnitude:g} {unit}: "
              f"{report['pair_count']} mirror pair(s)")
    return failures


def run(args):
    ctrls = resolve_controllers(args.controllers,
                                rudin_model=args.rl_model_rudin,
                                ours_model=args.rl_model_ours)
    if args.wbic_workers < 1:
        raise ValueError("--wbic-workers must be positive")
    if args.wbic_workers > 1 and any(c.kind != "wbic" for c in ctrls):
        raise ValueError("--wbic-workers > 1 is supported only for a Kim/WBIC-only sweep")
    for spec in (getattr(args, "candidate", None) or []):
        if "=" not in spec:
            raise ValueError(f"--candidate expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"--candidate expects NAME=PATH, got {spec!r}")
        ctrls.append(Controller(name, "rl", f"rl_{name}", f"{name}: RL candidate",
                                path))
    dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
    raw = args.impulses
    if raw is None:
        raw = (DEFAULT_KICKS_MPS if args.disturbance == "velocity"
               else DEFAULT_IMPULSES_NS)
    impulses = [float(x) for x in raw.split(",") if x.strip()]
    test = _run_folder(args)
    pair_failures: list[str] = []
    print(f"[sweep] run folder: results/{test}")

    for c in ctrls:
        print("\n" + "=" * 72)
        print(f"  {c.key}: {c.label}   ({c.kind})   tag={c.tag}")
        print("=" * 72)
        cells = []
        if not args.no_noforce:
            cells.append(noforce(seed=getattr(args, "seed", 42), frame=args.force_frame))
        for j in impulses:
            for d in dirs:
                if args.disturbance == "velocity":
                    cells.append(velocity_kick(
                        j, d, seed=getattr(args, "seed", 42),
                        frame=args.force_frame, onset_phase=args.onset_phase,
                        semantics=args.push_semantics))
                else:
                    cells.append(impulse(j, d, seed=getattr(args, "seed", 42),
                                         frame=args.force_frame,
                                         onset_phase=args.onset_phase))
        for spec in cells:
            if spec.disturbance == "velocity":
                detail = f"dv={spec.push_velocity:g} m/s, {spec.push_semantics}"
            else:
                detail = f"F={spec.force_magnitude:.0f}N for {spec.on_duration}s"
            print(f"\n-- {c.tag} / {spec.cell_name} ({detail}) --")
            ok = runner.run_cell(
                controller=c.key, spec=spec, runs=args.runs, test=test,
                controller_tag=c.tag, model_path=c.model_path,
                retries=args.retries, skip_existing=args.skip_existing,
                trace_runs=args.trace_runs,
                randomize_init=not args.no_randomize_init,
                survival_only=getattr(args, "survival_only", False),
                run_past_unhealthy=getattr(args, "run_past_unhealthy", False),
                action_ablation=getattr(args, "action_ablation", "none"),
                wbic_workers=args.wbic_workers,
                wbic_port_base=args.wbic_port_base,
            )
            if not ok:
                raise RuntimeError(f"evaluation cell failed: {c.tag}/{spec.cell_name}")
        # Mirror validation hashes the pre-push simulator log; a
        # survival-only run has no log to hash, so there is nothing to check.
        if not getattr(args, "survival_only", False):
            pair_failures += _verify_lateral_pairs(
                test, c, impulses, dirs, args.force_frame,
                disturbance=args.disturbance, semantics=args.push_semantics)
    print(f"\n[sweep] done -> results/{test}")
    print(f"[sweep] plot with:  python3 run.py plot --run {test}")
    if pair_failures:
        raise RuntimeError(
            "left/right mirror counterfactual failed for "
            + str(len(pair_failures)) + " cell pair(s); every other cell "
            "completed and is on disk:\n  " + "\n  ".join(pair_failures))
