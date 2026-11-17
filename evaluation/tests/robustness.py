#!/usr/bin/env python3
"""Held-out non-terrain robustness matrix for the paper protocol.

Each condition uses the normal evaluator and common failure/recovery scorer.
The changed quantity is recorded in ``cell_meta.json`` via ``ForceSpec.extra``;
there are no copied per-condition TOML files.  Terrain is intentionally absent:
the current flat MuJoCo model cannot make it a matched perturbation across the
three arms, so claiming terrain robustness would be misleading.
"""

from __future__ import annotations

import datetime as _dt

if __package__ and __package__.startswith("evaluation."):
    from ..core import runner
    from ..core.controllers import resolve_controllers
    from ..core.forces import DEFAULT_FRAME, FORCE_FRAMES, impulse
else:
    from core import runner
    from core.controllers import resolve_controllers
    from core.forces import (DEFAULT_FRAME, FORCE_FRAMES, impulse,
                             velocity_kick)


# Values are intentional test conditions, not training randomisation.  The
# nominal cell inherits the single shared simulation config unchanged.
SCENARIOS = {
    "nominal": {},
    # 75 % of the MJCF nominal (1.0), the ratio this cell was designed
    # around when nominal was 0.6. Keeps the condition comparable across
    # the v1 plant change rather than silently becoming a harsher test.
    "low_friction": {"evaluation_friction": 0.75},
    "sensor_x2": {
        "sensor_joint_position_noise": 0.02,
        "sensor_joint_velocity_noise": 3.0,
        "sensor_imu_orientation_noise": 0.10,
        "sensor_imu_gyro_noise": 0.40,
        "sensor_imu_accel_noise": 0.20,
    },
}
DURATIONS = {"impulse_short": 0.10, "impulse_long": 0.40}


def add_args(p):
    p.add_argument("--controllers", default="kim,ours")
    p.add_argument("--scenarios", default="nominal,low_friction,sensor_x2,impulse_short,impulse_long",
                   help="comma subset of: " + ",".join((*SCENARIOS, *DURATIONS)))
    p.add_argument("--dir", default="fwd")
    # 2.5 m/s sits in the transition band for a velocity ladder (every direction
    # is at zero survival by 5.0), where a robustness condition can actually
    # move survival. The old 6.0 default is a J in N.s and would put a velocity
    # run entirely past the cliff, measuring 0% in every cell.
    p.add_argument("--impulse", type=float, default=2.5,
                   help="fixed magnitude held across conditions; J in N.s for "
                        "--disturbance force, dv in m/s for velocity")
    p.add_argument("--disturbance", default="velocity",
                   choices=("force", "velocity"),
                   help="must match the disturbance the survival ladder used, "
                        "or this matrix measures a different experiment")
    p.add_argument("--push-semantics", default="add", choices=("set", "add"))
    p.add_argument("--runs", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--trace-runs", type=int, default=3)
    p.add_argument("--force-frame", choices=FORCE_FRAMES, default=DEFAULT_FRAME)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--rl-model-rudin", default=None)
    p.add_argument("--rl-model-ours", default=None)


def run(args):
    selected = [x.strip() for x in args.scenarios.split(",") if x.strip()]
    # A velocity kick is instantaneous: on_duration only schedules the ON
    # window, it does not spread the disturbance over time. The duration
    # conditions are therefore physically IDENTICAL to nominal under
    # --disturbance velocity, and running them would pad the matrix with
    # duplicate cells that look like a third condition. Drop them loudly.
    if args.disturbance == "velocity":
        dropped = [x for x in selected if x in DURATIONS]
        if dropped:
            print(f"[robustness] skipping {', '.join(dropped)}: pulse duration "
                  f"has no effect on an instantaneous velocity kick, so these "
                  f"cells would duplicate 'nominal'. Use --disturbance force to "
                  f"vary pulse duration.")
            selected = [x for x in selected if x not in DURATIONS]
    unknown = sorted(set(selected) - set(SCENARIOS) - set(DURATIONS))
    if unknown:
        raise ValueError("unknown robustness scenario(s): " + ", ".join(unknown))
    test = args.run_dir or (_dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "_robustness")
    controllers = resolve_controllers(args.controllers, rudin_model=args.rl_model_rudin,
                                      ours_model=args.rl_model_ours)
    print(f"[robustness] results/{test}; terrain excluded (unsupported matched scenario)")
    for scenario in selected:
        duration = DURATIONS.get(scenario, 0.2)
        extras = SCENARIOS.get(scenario, {})
        # Scenario name is part of the run folder, so an identical J cell name
        # cannot collide with a different physical condition.
        scenario_test = f"{test}/{scenario}"
        for controller in controllers:
            if args.disturbance == "velocity":
                spec = velocity_kick(args.impulse, args.dir, seed=args.seed,
                                     frame=args.force_frame,
                                     semantics=args.push_semantics)
            else:
                spec = impulse(args.impulse, args.dir, seed=args.seed,
                               frame=args.force_frame)
            spec.on_duration = duration
            spec.extra.update(extras)
            spec.validate()
            unit = "m/s" if args.disturbance == "velocity" else "N.s"
            print(f"-- {scenario}: {controller.tag}/{spec.cell_name} "
                  f"({args.impulse:g} {unit}, duration={duration:g}s) --")
            if not runner.run_cell(controller=controller.key, spec=spec,
                                   runs=args.runs, test=scenario_test,
                                   controller_tag=controller.tag,
                                   model_path=controller.model_path,
                                   retries=args.retries,
                                   skip_existing=args.skip_existing,
                                   trace_runs=args.trace_runs):
                raise RuntimeError(f"robustness cell failed: {scenario}/{controller.tag}")
    print(f"[robustness] done -> results/{test}")
