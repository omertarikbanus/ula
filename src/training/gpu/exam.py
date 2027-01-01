#!/usr/bin/env python3
"""The obstacle-course exam in the GPU simulator.

  python3 src/training/gpu/exam.py data/<run> [data/<run> ...] [--reflex 0|1]

128 fixed courses at the hardest level, 8 robots on each, told to walk at 0.8 m/s for up to
45 s, no kicks. Who gets past all four obstacles, what stops the others, and at what effort?
evaluation/course_exam.py is the same exam in MuJoCo. Writes exam.json into each run directory.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / "rl_env"), str(SRC / "training/gpu")]

from gpu.course import EXAMS, Exam, summary
from gpu.env import GpuEnv, cfg
from score import load


@torch.no_grad()
def examine(act, options, *, robots=8, seconds=45.0, device="cuda", seed=700):
    """The results of `robots` robots on each course; act maps observations to actions."""
    n = robots * EXAMS
    speed = {"push_mode": 0, "command_min": [0.8, 0, 0], "command_max": [0.8, 0, 0]}
    env = GpuEnv(n, device, seed=seed, max_steps=10**6, course="exam", override=speed,
                 **options | {"sim_config": cfg.CONFIG / "envpool_train_course.toml"})
    exam, obs = Exam(torch.arange(n) % EXAMS), env.reset()
    step = env.model.opt.timestep.numpy()[0]
    scale = torch.tensor([step, step, 1, step], device=device)    # sums over physics steps to integrals
    for _ in range(round(100 * seconds)):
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
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    parser.add_argument("--reflex", type=int, choices=(0, 1), help="bump reflex off or on (default: as trained)")
    parser.add_argument("--robots", type=int, default=8, help="per course")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    for run in args.runs:
        act, options = load(run, args.device)
        if args.reflex is not None:
            options["bump_reflex"] = bool(args.reflex)
        results = examine(act, options, robots=args.robots, device=args.device)
        print(f"{run.name}, reflex {'on' if options.get('bump_reflex') else 'off'}: {summary(results)}", flush=True)
        name = "exam.json" if args.reflex is None else f"exam_reflex{args.reflex}.json"
        (run / name).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
