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
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / "rl_env"))
# As a plain module: the package `common` imports EnvPool.
sys.path.append(str(SRC / "training/common"))

from export import save_sb3
from gpu.env import GpuEnv
from ppo import Learner
from provenance import REPO_ROOT, git


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--purpose", required=True, help="one line on why this run exists")
    parser.add_argument("--out", type=Path, required=True, help="run directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--observations", default="v0", choices=("v0", "v2", "v3"),
                        help="observation of the ULA environment of that name")
    parser.add_argument("--est-leg", action="store_true",
                        help="observe the per-leg force estimate (v2, v3)")
    parser.add_argument("--sim-config", type=Path, metavar="TOML",
                        help="simulation settings instead of envpool_train_ramp123.toml")
    parser.add_argument("--n-steps", type=int, default=32, help="steps per robot and round")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--ramp-steps", type=int, metavar="N",
                        help="steps over which the kicks grow (default: all of them)")
    parser.add_argument("--time-limit", type=float, default=math.inf, metavar="SECONDS",
                        help="stop and save after this time")
    parser.add_argument("--checkpoint-freq", type=int, default=10_000_000, metavar="N",
                        help="also save every N steps, as quadruped_ppo_model_ckpt_<steps>")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=1024, help="transitions per minibatch")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--std-init", type=float, default=0.30)
    parser.add_argument("--std-min", type=float, default=0.05)
    parser.add_argument("--std-max", type=float, default=0.50)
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
                   f"- purpose: {' '.join(args.purpose.split())}\n"
                   f"- commit: {commit}\n"
                   f"- command: {shlex.join(['python3', 'src/training/gpu/train.py', *argv])}\n")
    # The evaluation reads from it how to rebuild the policy's observation.
    settings = {name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items() if value != math.inf}
    settings.update(env_name=f"QuadrupedWBC-{args.observations}", contact_flags="schedule",
                    obs_blocks="est_leg" if args.est_leg else "")
    (args.out / "quadruped_ppo_model_manifest.json").write_text(
        json.dumps({"commit": commit, "args": settings}, indent=2) + "\n")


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
    write_run_record(args, argv)
    started = time.perf_counter()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    options = {"sim_config": args.sim_config} if args.sim_config else {}
    env = GpuEnv(args.num_envs, device, seed=args.seed, observations=args.observations,
                 est_leg=args.est_leg, total_steps=args.ramp_steps or args.total_timesteps, **options)
    learner = Learner(env.num_envs, env.num_obs, env.num_actions, device, n_steps=args.n_steps,
                      learning_rate=args.learning_rate, batch_size=args.batch_size,
                      n_epochs=args.epochs, ent_coef=args.ent_coef, std_init=args.std_init,
                      std_min=args.std_min, std_max=args.std_max)
    episodes = Episodes(env.num_envs, device)
    learner.start(env.reset())
    model_path = args.out / "quadruped_ppo_model"
    next_save = args.checkpoint_freq

    with open(args.out / "progress.jsonl", "w") as progress:
        while (learner.num_timesteps < args.total_timesteps
               and time.perf_counter() - started < args.time_limit):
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
            stats = learner.update()
            end = clock()

            row = dict(steps=learner.num_timesteps, time_s=end - started,
                       steps_per_s=args.n_steps * env.num_envs / (end - round_start),
                       sim_s=sim_s, policy_s=policy_s, update_s=end - now,
                       **episodes.read(), **stats)
            progress.write(json.dumps(row) + "\n")
            progress.flush()
            ended = ("no episode ended" if not row["episodes"] else
                     "reward {ep_reward:.1f}, length {ep_length:.0f}, falls {fall_share:.0%} "
                     "of {episodes} episodes".format(**row))
            print("{steps:,} steps | {steps_per_s:,.0f} steps/s | simulation {sim_s:.2f} s, "
                  "policy {policy_s:.2f} s, update {update_s:.2f} s | ".format(**row) + ended
                  + " | std {std:.3f} | KL {kl:.4f}".format(**row), flush=True)

            if learner.num_timesteps >= next_save:
                save_sb3(f"{model_path}_ckpt_{learner.num_timesteps}", learner, env)
                next_save = learner.num_timesteps + args.checkpoint_freq
    save_sb3(model_path, learner, env)


if __name__ == "__main__":
    main()
