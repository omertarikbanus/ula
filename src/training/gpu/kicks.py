#!/usr/bin/env python3
"""Score policies in the GPU simulator: how many robots stay up after one kick.

  python3 src/training/gpu/kicks.py data/<run> [data/<run> ...]

The protocol is that of the velocity sweep in evaluation/: walk at 0.8 m/s, one
sudden change of the trunk's velocity by 3 or 4 m/s in one of six directions of
the trunk, at a random phase of the gait. Works for policies of the CPU trainer
too, if they walk on flat ground. Writes kicks.json into each run directory.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / "rl_env"), str(SRC / "training/gpu")]

from export import load_sb3
from gpu.env import GpuEnv

DIRECTIONS = {"fwd": (1, 0, 0), "back": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0),
              "up": (0, 0, 1), "down": (0, 0, -1)}
KICKS = [(direction, speed) for speed in (3.0, 4.0) for direction in DIRECTIONS]


def to_world(quaternion, v):
    """Rotates v by quaternions (w, x, y, z)."""
    w, axis = quaternion[:, :1], quaternion[:, 1:]
    t = 2 * torch.linalg.cross(axis, v)
    return v + w * t + torch.linalg.cross(axis, t)


@torch.no_grad()
def survival(act, options, *, kicks=KICKS, robots=512, seconds=6.0, device="cuda", seed=100):
    """Percent of the robots that stay up for `seconds` after each kick (direction,
    m/s). act maps observations to actions; options are those of GpuEnv."""
    n = robots * len(kicks)
    speed = {"push_mode": 0, "command_min": [0.75, 0, 0], "command_max": [0.85, 0, 0]}
    env = GpuEnv(n, device, seed=seed, max_steps=10**6, override=speed, **options)
    group = torch.arange(n, device=device) // robots
    kick = torch.tensor([[v * x for x in DIRECTIONS[d]] for d, v in kicks], device=device)[group]
    generator = torch.Generator(device).manual_seed(seed)
    kicked_at = torch.randint(160, 240, (n,), device=device, generator=generator)    # steps of 10 ms
    up = torch.ones(n, dtype=torch.bool, device=device)
    obs = env.reset()
    for step in range(240 + round(100 * seconds)):
        now = (kicked_at == step).nonzero()[:, 0]
        if len(now):
            env.qvel[now, :3] += to_world(env.qpos[now, 3:7], kick[now])
        obs, _, fell, *_ = env.step(act(obs))
        up &= ~(fell & (step - kicked_at < 100 * seconds))
    env.check()
    env.close()
    share = 100 * up.double().view(len(kicks), robots).mean(1)
    return {f"{d}_{v:g}": round(x, 1) for (d, v), x in zip(kicks, share.tolist())}


def score(run, **settings):
    """Survival of the final policy in a run directory."""
    model = run / "quadruped_ppo_model"
    args = json.loads(Path(f"{model}_manifest.json").read_text())["args"]
    options = dict(env_name=args["env_name"], obs_blocks=args.get("obs_blocks") or "",
                   contact_flags=args.get("contact_flags") or "schedule")
    policy, normalizer = load_sb3(model, settings.get("device", "cuda"))
    return survival(lambda obs: policy.mean(normalizer.normalize_obs(obs)).clamp(-1, 1),
                    options, **settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    parser.add_argument("--robots", type=int, default=512, help="per kick")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    print(f"Percent of {args.robots} robots that stay up, GPU simulator, kicks of 3 and 4 m/s")
    print(f"{'':32}" + "".join(f"{d + ' ' + format(v, 'g'):>8}" for d, v in KICKS) + "    mean")
    for run in args.runs:
        result = score(run, robots=args.robots, device=args.device)
        mean = sum(result.values()) / len(result)
        print(f"{run.name:32}" + "".join(f"{x:8.0f}" for x in result.values()) + f"{mean:8.1f}",
              flush=True)
        (run / "kicks.json").write_text(json.dumps(
            {"robots": args.robots, "mean": round(mean, 1), "survival": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
