#!/usr/bin/env python3
"""
inspect.py — Scan ONE force parameter over a range for one controller.

Generic single-parameter study: hold direction + impulse fixed, vary one
external_force_* field (e.g. onset window, on_duration) across a range, and log
a survival curve. Each scanned value gets its own results subdir so cell names
stay clean.

Example:
  run.py inspect --controller X --param on_duration --range 0.05,0.4,8 \
                 --dir fwd --impulse 6
"""

from __future__ import annotations

import numpy as np

if __package__ and __package__.startswith("evaluation."):
    from ..core import runner
    from ..core.controllers import resolve_controllers
    from ..core.forces import FORCE_FRAMES, impulse
else:
    from core import runner
    from core.controllers import resolve_controllers
    from core.forces import FORCE_FRAMES, impulse

# Fields that are safe to scan (they map to real ForceSpec attributes).
SCANNABLE = {"on_duration", "off_duration", "onset_phase", "onset_cycle", "seed", "impulse"}


def add_args(p):
    p.add_argument("--controller", default="X", help="single controller B/X/Y")
    p.add_argument("--param", required=True, choices=sorted(SCANNABLE),
                   help="ForceSpec field to scan")
    p.add_argument("--range", required=True, help="start,stop,n (inclusive linspace)")
    p.add_argument("--dir", default="fwd", help="push direction (fixed)")
    p.add_argument("--impulse", type=float, default=6.0, help="impulse N·s (fixed)")
    p.add_argument("--force-frame", choices=FORCE_FRAMES, default="world",
                   help="coordinate frame for force vectors (default: world)")
    p.add_argument("--runs", type=int, default=15)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--rl-model-rudin", default=None,
                   help="override the Rudin end-to-end RL model path (container)")
    p.add_argument("--rl-model-ours", default=None,
                   help="override the RL+WBIC model path (container); also the generic slot for ad hoc checkpoints")


def run(args):
    c = resolve_controllers(args.controller,
                            rudin_model=args.rl_model_rudin,
                            ours_model=args.rl_model_ours)[0]
    start, stop, n = args.range.split(",")
    values = np.linspace(float(start), float(stop), int(n))

    print("=" * 72)
    print(f"  inspect {args.param} over {values.tolist()} — {c.label}")
    print("=" * 72)
    for v in values:
        # The onset window and the left/right mirror offset are both derived
        # from the gait period, which differs per controller.
        spec = impulse(args.impulse, args.dir, frame=args.force_frame,
                       )
        cur = getattr(spec, args.param)
        setattr(spec, args.param, type(cur)(v) if cur is not None else float(v))
        # Distinct results subdir per scanned value keeps the standard cell name.
        test = f"inspect_{args.param}_{float(v):g}".replace(".", "p")
        print(f"\n-- {test} / {c.tag} / {spec.cell_name} "
              f"({args.param}={getattr(spec, args.param)}) --")
        runner.run_cell(controller=c.key, spec=spec, runs=args.runs,
                        test=test, controller_tag=c.tag, model_path=c.model_path,
                        retries=args.retries, skip_existing=args.skip_existing)
    print("\n[inspect] done.")
