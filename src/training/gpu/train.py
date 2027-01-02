#!/usr/bin/env python3
"""Train a policy with PPO on robots simulated on the GPU.

  python3 src/training/gpu/train.py --purpose "<why>" --out data/<run>

Writes RUN.md, progress.jsonl (one line per round) and the policy as
quadruped_ppo_model.zip with its _vecnormalize.pkl and _manifest.json, which the
evaluation loads.
"""

import argparse
import json
import math
import os
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / "rl_env"))
sys.path.append(str(SRC / "training"))

from common.provenance import REPO_ROOT, git
from export import fold, load_sb3, save_sb3, widths
from gpu.config import BLOCKS, CONTACT_FLAGS, OBSERVATIONS, POLICY_OPTIONS
from gpu.env import GpuEnv
from ppo import Learner


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--purpose", required=True, help="one line on why this run exists")
    parser.add_argument("--out", type=Path, required=True, help="run directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--env-name", default="QuadrupedWBC-v0", choices=OBSERVATIONS,
                        help="whose observation the policy gets")
    parser.add_argument("--obs-blocks", default="", metavar="A,B",
                        help="force blocks of v2 and v3 to observe: " + ", ".join(BLOCKS))
    parser.add_argument("--contact-flags", default="schedule", choices=CONTACT_FLAGS,
                        help="source of the four contact inputs")
    parser.add_argument("--terrain-max-height", type=float, default=0.0, metavar="M",
                        help="bumps up to this height, with a level per robot (default 0: flat)")
    parser.add_argument("--terrain-course", action="store_true",
                        help="obstacle courses, with a level per robot, 20 s per episode and their own kicks")
    parser.add_argument("--swing-height-action", action="store_true",
                        help="a 26th action sets the swing height")
    parser.add_argument("--swing-curve-action", action="store_true",
                        help="eight actions instead set every leg's swing height, and in which part of "
                             "its swing the foot only rises before it moves ahead")
    parser.add_argument("--swing-height-start", type=float, default=0.15, metavar="M",
                        help="swing height that the policy starts from, 0.05 to 0.25 (default 0.15)")
    parser.add_argument("--bump-reflex", action="store_true",
                        help="the controller steps high for 2 s after a front foot bumps into something")
    parser.add_argument("--energy-cost", type=float, default=0.0, metavar="PER_W",
                        help="reward lost per W of the motors' mean |power|, growing over the first quarter of the run")
    parser.add_argument("--privileged-critic", action="store_true",
                        help="the critic also sees the ground, the true velocity and the foot forces")
    parser.add_argument("--privileged-actor", action="store_true",
                        help="the policy sees all that too: an upper limit to compare others with, not for "
                             "a robot (not with --history-frames)")
    parser.add_argument("--history-frames", type=int, default=0, metavar="N",
                        help="the policy also sees N past frames, 40 ms apart, through a small network "
                             "that learns to predict what only the critic sees (needs --privileged-critic)")
    parser.add_argument("--sim-config", type=Path, metavar="TOML",
                        help="simulation settings instead of envpool_train_ramp123.toml, or "
                             "envpool_train_course.toml with --terrain-course")
    parser.add_argument("--mirror", action="store_true",
                        help="a policy that is its own left-right mirror image, so that every sample teaches "
                             "both sides (not with --history-frames)")
    parser.add_argument("--start-from", type=Path, metavar="RUN",
                        help="go on with the policy of this run directory instead of a new one; its action "
                             "noise starts at --std-init")
    parser.add_argument("--n-steps", type=int, default=32, help="steps per robot and round")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--ramp-steps", type=int, metavar="N",
                        help="steps over which the kicks grow (default: all of them)")
    parser.add_argument("--time-limit", type=float, default=math.inf, metavar="SECONDS",
                        help="stop and save after this time")
    parser.add_argument("--checkpoint-freq", type=int, default=10_000_000, metavar="N",
                        help="also save every N steps, as quadruped_ppo_model_ckpt_<steps>; 0: never")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--learning-rate-final", type=float, metavar="RATE",
                        help="lower the learning rate linearly to this over the run")
    parser.add_argument("--batch-size", type=int, default=1024, help="transitions per minibatch")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--std-init", type=float, default=0.30)
    parser.add_argument("--std-min", type=float, default=0.05)
    parser.add_argument("--std-max", type=float, default=0.50)
    parser.add_argument("--std-final", type=float, metavar="STD",
                        help="lower the limit of the action noise linearly from --std-max to this")
    return parser.parse_args(argv)


def write_run_record(args, argv):
    if not args.purpose.strip():
        raise SystemExit("--purpose must not be empty")
    args.out.mkdir(parents=True, exist_ok=True)
    commit = os.environ.get("ULA_COMMIT")    # set where the code came without its repository
    if not commit:
        commit = git(REPO_ROOT, "rev-parse", "HEAD").strip()
        commit += " (dirty)" if git(REPO_ROOT, "status", "--porcelain").strip() else ""
    with open(args.out / "RUN.md", "x") as file:    # an earlier run is never overwritten
        file.write(f"# {args.out.resolve().name}\n\n"
                   f"- started: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                   f"- status: running\n"
                   f"- purpose: {' '.join(args.purpose.split())}\n"
                   f"- commit: {commit}\n"
                   f"- command: {shlex.join(['python3', 'src/training/gpu/train.py', *argv])}\n")
    # The evaluation reads from it how to rebuild the policy's observation.
    settings = {name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items() if value != math.inf}
    (args.out / "quadruped_ppo_model_manifest.json").write_text(
        json.dumps({"git": {"ula": {"head": commit.split()[0], "dirty": "dirty" in commit}},
                    "args": settings}, indent=2) + "\n")


def finish_run_record(args):
    record = args.out / "RUN.md"
    record.write_text(record.read_text().replace("- status: running\n", "- status: finished\n"))


class Episodes:
    """Reward, length and end of the episodes that finished since the last read."""

    def __init__(self, num_envs, device):
        self.reward = torch.zeros(num_envs, device=device)
        self.length = torch.zeros(num_envs, device=device)
        self.totals = torch.zeros(4, device=device)

    def add(self, reward, terminated, truncated):
        done = terminated | truncated
        self.reward += reward
        self.length += 1
        self.totals += torch.stack((done.sum(), (self.reward * done).sum(),
                                    (self.length * done).sum(), terminated.sum()))
        self.reward *= ~done
        self.length *= ~done

    def read(self):
        count, reward, length, falls = self.totals.tolist()
        self.totals.zero_()
        mean = (lambda total: total / count) if count else (lambda total: None)
        return dict(episodes=int(count), ep_reward=mean(reward), ep_length=mean(length),
                    fall_share=mean(falls))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.std_min <= 0 or not (args.std_min <= args.std_init <= args.std_max):
        raise SystemExit("require 0 < --std-min <= --std-init <= --std-max")
    if args.std_final is not None and not (args.std_min <= args.std_final <= args.std_max):
        raise SystemExit("require --std-min <= --std-final <= --std-max")
    if args.learning_rate < 0 or (args.learning_rate_final is not None and args.learning_rate_final < 0):
        raise SystemExit("learning rates must be non-negative")
    if args.mirror and args.history_frames:
        raise SystemExit("--mirror does not go with --history-frames")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested, but no GPU is available (pass --device cpu to run on CPU)")
    if args.terrain_course and not args.sim_config:
        args.sim_config = Path("src/controller/config/robots/sim/envpool_train_course.toml")
    args.privileged_critic |= args.privileged_actor
    write_run_record(args, argv)
    started = time.perf_counter()
    torch.manual_seed(args.seed)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    options = {name: getattr(args, name) for name in ("env_name", *POLICY_OPTIONS, "sim_config")
               if getattr(args, name)}
    env = GpuEnv(args.num_envs, device, seed=args.seed, stagger=True,
                 terrain_max_height=args.terrain_max_height, privileged_critic=args.privileged_critic,
                 course="train" if args.terrain_course else None,
                 max_steps=2000 if args.terrain_course else 1000,
                 total_steps=args.ramp_steps or args.total_timesteps, **options)
    if args.start_from:
        policy, normalizer = load_sb3(args.start_from / "quadruped_ppo_model", device)
        weights = fold(policy.state_dict()) if args.mirror else policy.state_dict()
    learner = Learner(env.num_envs, env.num_obs, env.num_actions, device,
                      widths=widths(weights) if args.start_from else (256, 128),
                      actor_obs=env.num_obs if args.privileged_actor else env.actor_obs,
                      history=env.history, mirror=env.mirror() if args.mirror else None, n_steps=args.n_steps,
                      learning_rate=args.learning_rate, batch_size=args.batch_size,
                      n_epochs=args.epochs, ent_coef=args.ent_coef, std_init=args.std_init,
                      std_min=args.std_min, std_max=args.std_max)
    if args.start_from:
        learner.go_on(weights, normalizer)
    elif args.swing_height_action or args.swing_curve_action:    # -1 to 1 is 0.05 to 0.25 m
        learner.policy.action_net.bias.data[25:29] = (args.swing_height_start - 0.15) / 0.10
    episodes = Episodes(env.num_envs, device)
    learner.start(env.reset())
    model_path = args.out / "quadruped_ppo_model"
    next_save = args.checkpoint_freq or math.inf
    final = lambda value, start: start if value is None else value
    rate_final = final(args.learning_rate_final, args.learning_rate)
    std_final = final(args.std_final, args.std_max)

    # Open progress.jsonl on the first completed round so a failure before round 1
    # leaves no progress file and can be retried under the same run name.
    progress = None
    try:
        while (learner.num_timesteps < args.total_timesteps
               and time.perf_counter() - started < args.time_limit):
            env.energy_cost = args.energy_cost * min(1, 4 * learner.num_timesteps / args.total_timesteps)
            sim_s = policy_s = 0.0
            round_start = now = clock()
            for _ in range(args.n_steps):
                actions = learner.act()
                acted = clock()
                obs, reward, terminated, truncated, final_obs, _ = env.step(actions)
                stepped = clock()
                learner.record(obs, reward, terminated, truncated, final_obs)
                episodes.add(reward, terminated, truncated)
                sim_s += stepped - acted
                policy_s += acted - now
                now = clock()
                policy_s += now - stepped
            left = max(0.0, 1 - learner.num_timesteps / args.total_timesteps)
            learner.set_limits(rate_final + left * (args.learning_rate - rate_final),
                               std_final + left * (args.std_max - std_final))
            stats = learner.update()
            end = clock()

            row = dict(steps=learner.num_timesteps, time_s=end - started,
                       steps_per_s=args.n_steps * env.num_envs / (end - round_start),
                       sim_s=sim_s, policy_s=policy_s, update_s=end - now,
                       kick_limit=env.push_ceiling(), broken_robots=env.check(),
                       terrain_height=env.ground.mean_height() if env.ground else 0.0,
                       **episodes.read(), **stats)
            if progress is None:
                progress = open(args.out / "progress.jsonl", "w")
            progress.write(json.dumps(row) + "\n")
            progress.flush()
            ended = ("no episode ended" if not row["episodes"] else
                     "reward {ep_reward:.1f}, length {ep_length:.0f}, falls {fall_share:.0%} "
                     "of {episodes} episodes".format(**row))
            print("{steps:,} steps | {steps_per_s:,.0f} steps/s | simulation {sim_s:.2f} s, "
                  "policy {policy_s:.2f} s, update {update_s:.2f} s | "
                  "kicks to {kick_limit:g} m/s | ".format(**row) + ended
                  + (" | {broken_robots} BROKEN ROBOTS".format(**row) if row["broken_robots"] else "")
                  + (" | course level {terrain_height:.2f}" if args.terrain_course else
                     " | bumps {terrain_height:.3f} m" if env.ground else "").format(**row)
                  + " | std {std:.3f} | KL {kl:.4f}".format(**row), flush=True)

            if learner.num_timesteps >= next_save:
                save_sb3(f"{model_path}_ckpt_{learner.num_timesteps}", learner, env)
                next_save = learner.num_timesteps + args.checkpoint_freq
    finally:
        if progress is not None:
            progress.close()
    save_sb3(model_path, learner, env)
    finish_run_record(args)


if __name__ == "__main__":
    main()
