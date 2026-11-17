#!/usr/bin/env python3
"""
ablation.py — Compare a controller against variants with one learned command
group held at its neutral value, or with the ForceSpec toggled.

Two families:

  * force-config toggles (`--feature pulse`): impulse vs sustained force.
  * learned-channel ablations (`--feature velocity|footsteps|height|gait|grf`,
    or `channels` for all of them plus the unablated arm in one invocation).

Every invocation writes to a TIMESTAMPED results folder so a re-run never
overwrites an earlier collection. Pass --run-dir to pin an exact name.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import replace

if __package__ and __package__.startswith("evaluation."):
    from ..core import runner
    from ..core.controllers import resolve_controllers
    from ..core.forces import (DIR_ORDER, FORCE_FRAMES, impulse, noforce,
                               velocity_kick)
else:
    from core import runner
    from core.controllers import resolve_controllers
    from core.forces import (DIR_ORDER, FORCE_FRAMES, impulse, noforce,
                             velocity_kick)

# Learned command groups -> the action_ablation mode that neutralises each.
# Every mode is verified against MdlRLCommandSource::applyCommand_():
#   no_velocity   idx 0:3   -> 0 residual on the commanded body velocity
#   no_footsteps  idx 15:23 -> planner's nominal Raibert target
#   fixed_height  idx 23    -> 0 height residual
#   fixed_gait    idx 24    -> exactly kDefaultPhaseDelta
#   zero_grf      idx 3:15  -> action 0 (Fx/Fy 0 N, Fz 125 N/leg). See the long
#                              note in core/_rl_eval.py: the GRF channel
#                              REPLACES the stance force, so no model-based
#                              neutral exists in this path. User decision.
CHANNEL_FEATURES = {
    "velocity": "no_velocity",
    "footsteps": "no_footsteps",
    "height": "fixed_height",
    "gait": "fixed_gait",
    "grf": "zero_grf",
    "all": "zero_action",
}

# The Experiment A / B variant set: unablated reference + one variant per
# channel. Ordered so the reference collects first and a truncated run still
# has something to compare against.
CHANNEL_SET = ("velocity", "footsteps", "height", "gait", "grf")


def _variants(feature, base, skip_reference=False, reference_only=False):
    """Return {variant_tag: (ForceSpec, action_ablation)}.

    `skip_reference` omits the unablated "full" arm, for campaigns whose
    reference cells are collected elsewhere. The ablated cells are then only
    interpretable against that external reference, so it must be collected on
    the same rungs, seeds and build.
    """
    if feature == "pulse":
        # impulse (single 0.2s) vs sustained (force held for the episode)
        return {
            "impulse": (base, "none"),
            "sustained": (replace(base, off_duration=0.0), "none"),
        }
    if reference_only:
        return {"full": (base, "none")}
    if feature == "channels":
        out = {} if skip_reference else {"full": (base, "none")}
        for name in CHANNEL_SET:
            out[f"no_{name}"] = (base, CHANNEL_FEATURES[name])
        return out
    if feature in CHANNEL_FEATURES:
        out = {} if skip_reference else {"full": (base, "none")}
        out[f"no_{feature}"] = (base, CHANNEL_FEATURES[feature])
        return out
    raise ValueError(f"unknown ablation feature {feature!r}")


def add_args(p):
    p.add_argument("--controller", default="ours")
    p.add_argument("--feature", default="pulse",
                   choices=("pulse", "channels") + tuple(CHANNEL_FEATURES))
    p.add_argument("--dirs", default="fwd,left")
    p.add_argument("--impulses", default=None,
                   help="comma list of magnitudes: J in N·s for "
                        "--disturbance force, delta-v in m/s for velocity. "
                        "Rungs must come from the frozen paper ladder.")
    # Retained so existing scripts keep working; --impulses wins when both given.
    p.add_argument("--impulse", type=float, default=2.5,
                   help="single magnitude (alias for a one-entry --impulses)")
    p.add_argument("--nominal", action="store_true",
                   help="undisturbed cells: ignore --dirs/--impulses and run "
                        "one noforce cell per variant (Experiment B)")
    p.add_argument("--nominal-speed", type=float, default=None,
                   help="commanded forward speed in m/s. Default: leave "
                        "initstate.NOMINAL_SPEED (0.8) untouched. The paper's "
                        "nominal-locomotion anchor is 0.7.")
    p.add_argument("--disturbance", default="velocity",
                   choices=("force", "velocity"),
                   help="must match the disturbance the survival ladder used")
    p.add_argument("--push-semantics", default="add", choices=("set", "add"))
    p.add_argument("--force-frame", choices=FORCE_FRAMES, default="world",
                   help="coordinate frame for force vectors (default: world)")
    p.add_argument("--runs", type=int, default=15)
    p.add_argument("--seed", type=int, default=42,
                   help="base force-RNG seed; episode i uses seed+i (WBIC) or "
                        "seed+i+1 (serial RL). Paper cells start at 120.")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--trace-runs", type=int, default=3,
                   help="archive the full timeseries for the first N runs per "
                        "cell; set equal to --runs for full logging")
    p.add_argument("--survival-only", action="store_true",
                   help="vectorised survival, no traces and no journal "
                        "metrics. Cannot produce CoT/torque/tracking tables.")
    p.add_argument("--no-randomize-init", action="store_true")
    p.add_argument("--reference-only", action="store_true",
                   help="collect ONLY the unablated 'full' arm — the control "
                        "cells for a campaign whose ablated arms already exist.")
    p.add_argument("--skip-reference", action="store_true",
                   help="omit the unablated 'full' arm (its cells are being "
                        "collected elsewhere). The ablated cells then MUST be "
                        "compared against a reference on identical rungs, "
                        "seeds and build, or not at all.")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--test-name", default="ablation",
                   help="run title; folder is <YYYYmmdd-HHMMSS>_<title>_<variant>")
    p.add_argument("--run-dir", default=None,
                   help="exact results folder prefix (skips the timestamp)")
    p.add_argument("--rl-model-rudin", default=None,
                   help="override the Rudin end-to-end RL model path (container)")
    p.add_argument("--rl-model-ours", default=None,
                   help="override the RL+WBIC model path (container); also the generic slot for ad hoc checkpoints")


def _folder_prefix(args) -> str:
    """<YYYYmmdd-HHMMSS>_<title> — one timestamped prefix per invocation."""
    if getattr(args, "run_dir", None):
        return args.run_dir
    title = re.sub(r"[^A-Za-z0-9._-]+", "-",
                   getattr(args, "test_name", None) or "ablation").strip("-")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{title or 'ablation'}"


def _magnitudes(args):
    if args.impulses:
        return [float(v) for v in args.impulses.split(",") if v.strip()]
    return [float(args.impulse)]


def run(args):
    c = resolve_controllers(args.controller,
                            rudin_model=args.rl_model_rudin,
                            ours_model=args.rl_model_ours)[0]
    prefix = _folder_prefix(args)
    dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
    mags = _magnitudes(args)

    if args.nominal:
        bases = [noforce(seed=args.seed, frame=args.force_frame)]
    else:
        bases = []
        for d in dirs:
            for m in mags:
                if args.disturbance == "velocity":
                    bases.append(velocity_kick(m, d, seed=args.seed,
                                               frame=args.force_frame,
                                               semantics=args.push_semantics))
                else:
                    bases.append(impulse(m, d, seed=args.seed,
                                         frame=args.force_frame))

    print("=" * 72)
    print(f"  ablation '{args.feature}' — {c.label}")
    print(f"  results prefix : {prefix}")
    print(f"  cells/variant  : {len(bases)}   runs/cell: {args.runs}")
    print(f"  base seed      : {args.seed}")
    print("=" * 72)

    ok = True
    for base in bases:
        for vtag, (spec, action_ablation) in _variants(
                args.feature, base, args.skip_reference,
                args.reference_only).items():
            test = f"{prefix}_{vtag}"
            print(f"\n-- {test} / {c.tag} / {spec.cell_name} "
                  f"/ ablation={action_ablation} --")
            ok &= runner.run_cell(
                controller=c.key, spec=spec, runs=args.runs,
                test=test, controller_tag=c.tag, model_path=c.model_path,
                retries=args.retries, skip_existing=args.skip_existing,
                trace_runs=args.trace_runs,
                randomize_init=not args.no_randomize_init,
                survival_only=args.survival_only,
                nominal_speed=args.nominal_speed,
                action_ablation=action_ablation)
    print(f"\n[ablation] done. prefix={prefix} complete={ok}")
    return ok
