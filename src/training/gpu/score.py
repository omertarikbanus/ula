#!/usr/bin/env python3
"""Score policies in the GPU simulator, in about a minute each.

  python3 src/training/gpu/score.py data/<run> [data/<run> ...]

Kicks: walk on flat ground at 0.8 m/s and get one kick, a sudden change of the
trunk's velocity by 3 or 4 m/s in one of six directions of the trunk, at a random
phase of the gait, as in the velocity sweep of evaluation/. How many stay up?
Bumps: walk 10 s at 0.8 m/s on bumps, with a random kick of up to 3 m/s every
1.6 s. How many fall?

Also for policies of the CPU trainer, unless they need the obstacle course's
inputs. Writes score.json into each run directory.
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
BUMPS = {"flat": 0, "12 cm": 6, "16 cm": 8}    # levels of ground.py at 0.16 m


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


@torch.no_grad()
def falls_on_bumps(act, options, *, robots=2048, seconds=10.0, device="cuda", seed=700):
    """Percent of the robots that fall on each ground of BUMPS."""
    n = robots * len(BUMPS)
    walk = {"push_mode": 2, "push_ceiling": [3.0] * 6, "command_min": [0.8, 0, 0],
            "command_max": [0.8, 0, 0]}
    env = GpuEnv(n, device, seed=seed, max_steps=10**6, terrain_max_height=0.16, override=walk,
                 **options)
    env.ramp = None    # the kicks have their full size from the start
    env.ground.level = torch.tensor(list(BUMPS.values()), device=device).repeat_interleave(robots)
    env.ground.move(torch.ones(n, dtype=torch.bool, device=device))
    down = torch.zeros(n, dtype=torch.bool, device=device)
    obs = env.reset()
    for _ in range(round(100 * seconds)):
        obs, _, fell, *_ = env.step(act(obs))
        down |= fell    # a robot that fell starts again and no longer counts
    env.check()
    env.close()
    share = 100 * down.double().view(len(BUMPS), robots).mean(1)
    return dict(zip(BUMPS, (round(x, 1) for x in share.tolist())))


def load(run, device):
    """The final policy in a run directory, as a function, and its GpuEnv options."""
    model = run / "quadruped_ppo_model"
    args = json.loads(Path(f"{model}_manifest.json").read_text())["args"]
    options = dict(env_name=args["env_name"], obs_blocks=args.get("obs_blocks") or "",
                   contact_flags=args.get("contact_flags") or "schedule",
                   swing_height_action=bool(args.get("swing_height_action")),
                   swing_curve_action=bool(args.get("swing_curve_action")),
                   bump_reflex=bool(args.get("bump_reflex")),
                   history_frames=args.get("history_frames") or 0)
    sim_config = args.get("sim_config") or args.get("sim_config_path")
    if sim_config:
        options["sim_config"] = sim_config
    policy, normalizer = load_sb3(model, device)
    return lambda obs: policy.mean(normalizer.normalize_obs(obs)).clamp(-1, 1), options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    parser.add_argument("--robots", type=int, default=512, help="per kick; four times as many "
                        "on each ground")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    print(f"Stay up after one kick, percent of {args.robots} robots each (3 and 4 m/s), and fall "
          f"on bumps with random kicks, percent of {4 * args.robots}")
    print(f"{'':28}" + "".join(f"{d + ' ' + format(v, 'g'):>8}" for d, v in KICKS) + "    mean |"
          + "".join(f"{ground:>7}" for ground in BUMPS))
    for run in args.runs:
        act, options = load(run, args.device)
        kicks = survival(act, options, robots=args.robots, device=args.device)
        bumps = falls_on_bumps(act, options, robots=4 * args.robots, device=args.device)
        mean = round(sum(kicks.values()) / len(kicks), 1)
        print(f"{run.name:28}" + "".join(f"{x:8.0f}" for x in kicks.values()) + f"{mean:8.1f} |"
              + "".join(f"{x:7.1f}" for x in bumps.values()), flush=True)
        (run / "score.json").write_text(json.dumps(
            {"robots_per_kick": args.robots, "mean_survival": mean, "survival": kicks,
             "falls_on_bumps": bumps}, indent=2) + "\n")


if __name__ == "__main__":
    main()
