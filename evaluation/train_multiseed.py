#!/usr/bin/env python3
"""Launch reproducible ICRA training seeds serially in ula-dev.

The default is a dry run. Pass --execute only after reviewing the printed
commands; each seed gets an isolated output directory and an explicit task ID.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "controller"))
from simulator_lock import SimulatorLock


ROOT = Path(__file__).resolve().parents[1]
ENVPOOL_DATA = ROOT / "data"
CONTAINER = "ula-dev"
DEFAULT_SEEDS = (11, 22, 33)


def command(family: str, seed: int, run_name: str, gamma_steps: int):
    container_dir = f"/app/data/{run_name}_{family}_seed{seed}"
    prefix = ["docker", "exec", "-w", "/app", CONTAINER, "python3", "-u"]
    if family == "gamma":
        return prefix + [
            "src/training/train.py", "--env-name", "QuadrupedWBC-v0",
            "--sim-config-path",
            "/app/src/controller/config/robots/sim/envpool_train_v1.toml",
            "--model-save-path", f"{container_dir}/model",
            "--tb-log-dir", f"{container_dir}/tb",
            "--total-timesteps", str(gamma_steps),
            "--checkpoint-freq", "2000000", "--seed", str(seed),
            "--force-seed", str(10000 + seed), "--force-new",
        ]
    return prefix + [
        "src/training/train_unitree.py", "--run-dir", container_dir,
        "--sim-config-path",
        "/app/src/controller/config/robots/sim/envpool_train_rudin.toml",
        "--seed", str(seed),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", default="gamma,rudin")
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--run-name", default="icra_common_sensors_v1")
    parser.add_argument("--gamma-steps", type=int, default=30_000_000)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)

    families = [value.strip() for value in args.families.split(",") if value.strip()]
    if any(value not in ("gamma", "rudin") for value in families):
        parser.error("families must be gamma and/or rudin")
    seeds = [int(value) for value in args.seeds.split(",")]
    if len(set(seeds)) < 3:
        parser.error("the paper protocol requires at least three distinct seeds")

    jobs = [{"family": family, "seed": seed,
             "command": command(family, seed, args.run_name, args.gamma_steps)}
            for family in families for seed in seeds]
    print(json.dumps(jobs, indent=2))
    if not args.execute:
        print("dry run; pass --execute to train serially")
        return 0

    for job in jobs:
        output = ENVPOOL_DATA / f"{args.run_name}_{job['family']}_seed{job['seed']}"
        if output.exists():
            raise FileExistsError(f"refusing to reuse training directory: {output}")
        with SimulatorLock(
                purpose=f"ICRA {job['family']} seed {job['seed']}",
                command=tuple(job["command"])):
            subprocess.run(job["command"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
