#!/usr/bin/env python3
"""The obstacle-course exam in the GPU simulator.

  python3 src/training/gpu/exam.py data/<run> [data/<run> ...] [--courses SEED COUNT] [--speed 0.8]

128 fixed courses at level 8 of 10, 8 robots on each, told to walk at 0.8 m/s for up to
45 s, no kicks. Who gets past all four obstacles, what stops the others, and at what effort?
evaluation/course_exam.py is the same exam in MuJoCo. Writes exam.json into each run directory; the names
of other exams say what is different. data/<run>/quadruped_ppo_model_ckpt_<steps> is a policy from the way.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / "rl_env"), str(SRC / "training/gpu")]

from gpu.course import EXAM, Exam, exam_suffix, summary
from gpu.env import GpuEnv, cfg
from score import load


@torch.no_grad()
def examine(act, options, *, seeds=EXAM, speed=0.8, robots=8, seconds=45.0, device="cuda", seed=700):
    """The results of `robots` robots on each course; act maps observations to actions. `seconds` is
    the time at 0.8 m/s."""
    n = robots * len(seeds)
    command = {"push_mode": 0, "command_min": [speed, 0, 0], "command_max": [speed, 0, 0]}
    env = GpuEnv(n, device, seed=seed, max_steps=10**6, course=seeds, override=command,
                 **options | {"sim_config": cfg.CONFIG / "envpool_train_course.toml"})
    exam, obs = Exam([*seeds] * robots), env.reset()
    step = env.model.opt.timestep.numpy()[0]
    scale = torch.tensor([step, step, 1, step], device=device)    # sums over physics steps to integrals
    for _ in range(round(100 * seconds * 0.8 / speed)):
        obs, _, fell, *_ = env.step(act(obs))
        x, y, effort = env.qpos[:, 0], env.qpos[:, 1], env.effort * scale
        if not exam.step(*(a.cpu().numpy() for a in (x, y, fell, effort))):
            break
    env.check()
    env.close()
    return exam.results()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories, or policies saved in them")
    parser.add_argument("--courses", nargs=2, type=int, metavar=("SEED", "COUNT"), default=(EXAM[0], len(EXAM)),
                        help="other courses than the exam's")
    parser.add_argument("--speed", type=float, default=0.8, help="commanded, m/s")
    parser.add_argument("--reflex", type=int, choices=(0, 1), help="bump reflex off or on (default: as trained)")
    parser.add_argument("--robots", type=int, default=8, help="per course")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    seeds = range(args.courses[0], sum(args.courses))
    for run in args.runs:
        act, options = load(run, args.device)
        if args.reflex is not None:
            options["bump_reflex"] = bool(args.reflex)
        results = examine(act, options, seeds=seeds, speed=args.speed, robots=args.robots, device=args.device)
        saved = "" if run.is_dir() else run.name.removeprefix("quadruped_ppo_model")
        name = "exam" + exam_suffix(seeds, args.speed) + saved + ("" if args.reflex is None else f"_reflex{args.reflex}")
        directory = run if run.is_dir() else run.parent
        print(f"{directory.name} {name}: {summary(results)}", flush=True)
        (directory / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
