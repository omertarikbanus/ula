#!/usr/bin/env python3
"""
random_disturbance.py — RPY response under the same continuous random-push
process used during training (config/robots/sim/envpool.toml's
external_force_* defaults), instead of one isolated fixed-direction pulse.

Uses ForceSpec's existing mode="random" path as-is (MdlSimDriver.cc already
implements it; nothing new on the simulator side): independent U(-max, +max) N
per axis, redrawn at the start of each on_duration window and released for
off_duration, repeating for the rest of the episode.
"""

from __future__ import annotations

import datetime as _dt

if __package__ and __package__.startswith("evaluation."):
    from ..core import runner
    from ..core.controllers import resolve_controllers
    from ..core.forces import FORCE_FRAMES, ForceSpec
else:
    from core import runner
    from core.controllers import resolve_controllers
    from core.forces import FORCE_FRAMES, ForceSpec


def add_args(p):
    p.add_argument("--controllers", default="kim,ours")
    p.add_argument("--runs", type=int, default=25)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--trace-runs", type=int, default=3)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--rl-model-rudin", default=None,
                   help="override the Rudin end-to-end RL model path (container)")
    p.add_argument("--rl-model-ours", default=None,
                   help="override the RL+WBIC model path (container); also the generic slot for ad hoc checkpoints")
    # Defaults match config/robots/sim/envpool.toml, the config Alpha trained
    # under: fx,fy ~ U(-40,40) N, fz ~ U(-20,20) N, 0.2s on / 0.2s off, world
    # frame, onset phase drawn U(0,1) after 3 whole gait cycles (no curriculum).
    p.add_argument("--force-max", default="40,40,20",
                   help="comma Fx,Fy,Fz max magnitude in N (per-axis uniform)")
    p.add_argument("--on-duration", type=float, default=0.2)
    p.add_argument("--off-duration", type=float, default=0.2)
    p.add_argument("--onset-phase", type=float, default=None,
                   help="pinned onset gait phase in [0, 1); default: drawn per "
                        "episode from the force RNG")
    p.add_argument("--force-frame", choices=FORCE_FRAMES, default="world")
    p.add_argument("--seed", type=int, default=42)


def _run_folder(args) -> str:
    if args.run_dir:
        return args.run_dir
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_random_disturbance"


def run(args):
    ctrls = resolve_controllers(args.controllers,
                                rudin_model=args.rl_model_rudin,
                                ours_model=args.rl_model_ours)
    force_max = tuple(float(v) for v in args.force_max.split(","))
    test = _run_folder(args)
    print(f"[random] run folder: results/{test}")
    for c in ctrls:
        print("\n" + "=" * 72)
        print(f"  {c.key}: {c.label}   ({c.kind})   tag={c.tag}")
        print("=" * 72)
        spec = ForceSpec(enable=True, mode="random", direction="fwd", impulse=0.0,
                         on_duration=args.on_duration, off_duration=args.off_duration,
                         onset_phase=args.onset_phase,
                         seed=args.seed, force_max=force_max, frame=args.force_frame)
        print(f"\n-- {c.tag} / {spec.cell_name} "
              f"(Fmax={force_max}N, {args.on_duration}s on / {args.off_duration}s off) --")
        ok = runner.run_cell(controller=c.key, spec=spec, runs=args.runs,
                             test=test, controller_tag=c.tag,
                             model_path=c.model_path, retries=args.retries,
                             skip_existing=args.skip_existing,
                             trace_runs=args.trace_runs)
        if not ok:
            raise RuntimeError(f"evaluation cell failed: {c.tag}/{spec.cell_name}")
    print(f"\n[random] done -> results/{test}")
