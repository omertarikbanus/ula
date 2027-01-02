#!/usr/bin/env python3
"""The obstacle-course exam in MuJoCo, in ula-dev.

  python3 evaluation/course_exam.py data/<run> [--courses SEED COUNT] [--speed 0.8] [--reflex 0|1] [--jobs 12]

The courses, the robots on them and the scoring are those of src/training/gpu/exam.py. Writes
exam_mujoco.json into the run directory, or a name that says what is different; about 15 minutes on 12 cores.
"""
import argparse
import json
import multiprocessing
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# At the end: src/rl_env also holds the sources of ula_envs, without the compiled part.
sys.path += [str(REPO / "src/rl_env"), str(REPO / "src/training")]

from gpu.config import POLICY_OPTIONS
from gpu.course import EXAM, Exam, add_to_scene, draw, exam_suffix, summary

GO2 = REPO / "src/controller/models/go2"


def walk(job):
    """The exam of a few robots on one course."""
    run, k, course, robots, reflex, speed = job
    import envpool
    import torch
    import ula_envs  # noqa: F401  (registers the Quadruped* task ids)
    from rollout import load_policy
    torch.set_num_threads(1)
    spec = json.loads((run / "quadruped_ppo_model_manifest.json").read_text())["args"]
    act = load_policy(str(run))
    with tempfile.TemporaryDirectory() as scene:
        scene = Path(scene)
        for part in ("robot.xml", "meshes"):
            (scene / part).symlink_to(GO2 / part)
        (scene / "scene.xml").write_text(add_to_scene(draw(course)[0], (GO2 / "scene.xml").read_text()))
        steps = round(3600 / speed)    # 45 s at 0.8 m/s
        env = envpool.make(
            spec["env_name"], env_type="gymnasium", num_envs=robots, batch_size=robots, num_threads=1,
            seed=700 + k, max_episode_steps=steps, wbc_randomize_init=True,
            privileged_observations=bool(spec.get("privileged_critic")),
            **{name: spec[name] for name in POLICY_OPTIONS if spec.get(name)}
            # The option is also an input, which policies of the GPU trainer do not have.
            | {"bump_reflex": reflex and "sim_config_path" in spec},
            sim_config_path=str(REPO / "src/controller/config/robots/sim/envpool_train_course.toml"),
            sim_config_overlay=f"""
[simulation]
model_path = "{scene}/scene.xml"
external_force_enable = false
[rl_command_source]
policy_random_velocity_enabled = false
desired_velocity = [{speed}, 0.0, 0.0]
policy_base_velocity = [{speed}, 0.0, 0.0]
[footstep_planner]
bump_reflex = {str(reflex).lower()}
[state_estimator]
contact_consistent_estimator_enable = {str(reflex).lower()}
""")
        exam, obs = Exam([course] * robots), env.reset()[0]
        for _ in range(steps):
            obs, _, ended, cut, info = env.step(act(obs))
            fell = (ended | cut) & ~info["time_out"].astype(bool)
            if not exam.step(info["x_position"], info["y_position"], fell, info["effort"]):
                break
        env.close()
    return exam


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run directory")
    parser.add_argument("--reflex", type=int, choices=(0, 1), help="bump reflex off or on (default: as trained)")
    parser.add_argument("--robots", type=int, default=8, help="per course")
    parser.add_argument("--courses", nargs=2, type=int, metavar=("SEED", "COUNT"), default=(EXAM[0], len(EXAM)),
                        help="other courses than the exam's")
    parser.add_argument("--speed", type=float, default=0.8, help="commanded, m/s")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    spec = json.loads((args.run / "quadruped_ppo_model_manifest.json").read_text())["args"]
    reflex = bool(spec.get("bump_reflex") if args.reflex is None else args.reflex)
    seeds = range(args.courses[0], sum(args.courses))
    jobs = [(args.run.resolve(), k, seed, args.robots, reflex, args.speed) for k, seed in enumerate(seeds)]
    with multiprocessing.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
        exam = Exam.join(pool.map(walk, jobs, chunksize=1))
    results = exam.results()
    name = "exam_mujoco" + exam_suffix(seeds, args.speed) + ("" if args.reflex is None else f"_reflex{args.reflex}")
    print(f"{args.run.name} {name}: {summary(results)}")
    (args.run / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
