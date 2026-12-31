#!/usr/bin/env python3
"""Run an EnvPool env and save obs, rew and every info key to a .npz file.

  rollout.py --env QuadrupedWBC-v0 --config <sim.toml> --envs 4 --steps 3000 \
      --policy data/epsilon_s0 --out rollout.npz \
      --overlay $'[rl_command_source]\npolicy_random_seed = 7'
  rollout.py --compare a.npz b.npz [--cols 0:54]

--policy is an SB3 checkpoint directory (quadruped_ppo_model.zip and its
_vecnormalize.pkl). The policy gets the first N observation inputs, N being the
checkpoint's own width (54 for v0 policies, as ObsWidthAdapter slices them
before VecNormalize in the evaluation harness), and acts deterministically.
Without --policy the actions are zero. The same --seed repeats a run bit for
bit, unless the config draws the pushes from entropy (external_force_seed = -1).
"""
import argparse
import ast
import os
import pickle
import sys
from collections import defaultdict

import numpy as np


def parse_kw(items):
    kw = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--env-kw expects key=value, got {item!r}")
        try:
            kw[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            kw[key] = value
    return kw


def load_policy(directory):
    """Return act(obs) -> actions: slice, normalize with the saved stats, predict."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from stable_baselines3 import PPO

    # The saved schedules are lambdas that do not deserialize across Python
    # versions; predict() does not use them.
    model = PPO.load(os.path.join(directory, "quadruped_ppo_model.zip"), device="cpu",
                     custom_objects={"lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0})
    with open(os.path.join(directory, "quadruped_ppo_model_vecnormalize.pkl"), "rb") as fh:
        stats = pickle.load(fh)
    mean, var = stats.obs_rms.mean, stats.obs_rms.var
    width = model.observation_space.shape[0]
    if mean.shape[0] != width:
        raise SystemExit(f"{directory}: VecNormalize stats are {mean.shape[0]} wide, "
                         f"the policy takes {width} inputs")

    def act(obs):
        if obs.shape[1] < width:
            raise SystemExit(f"{directory}: the policy takes {width} inputs but the env "
                             f"gives {obs.shape[1]} (wrong --env or --env-kw?)")
        x = np.asarray(obs[:, :width], dtype=np.float32)
        x = np.clip((x - mean) / np.sqrt(var + stats.epsilon), -stats.clip_obs, stats.clip_obs)
        return model.predict(x.astype(np.float32), deterministic=True)[0]

    return act


def rollout(args):
    import envpool
    import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

    kw = parse_kw(args.env_kw)
    if args.config:
        kw["sim_config_path"] = args.config
    if args.overlay:
        # A double-quoted "\n" reaches us as backslash-n; TOML needs a newline.
        kw["sim_config_overlay"] = args.overlay.replace("\\n", "\n")
    env = envpool.make(args.env, env_type="gymnasium", num_envs=args.envs,
                       batch_size=args.envs, seed=args.seed, **kw)
    act = load_policy(args.policy) if args.policy else None
    zeros = np.zeros((args.envs,) + env.action_space.shape, np.float32)

    rec = defaultdict(list)

    def record(obs, info, **rows):
        rec["obs"].append(obs)
        for key, value in rows.items():
            rec[key].append(value)
        for key, value in info.items():
            try:
                value = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError):  # skip non-numeric info entries
                continue
            rec["info_" + key].append(value)

    obs, info = env.reset()
    record(obs, info)
    for _ in range(args.steps):
        obs, rew, term, trunc, info = env.step(act(obs) if act else zeros)
        record(obs, info, rew=rew, term=term, trunc=trunc)
    env.close()

    rec = {k: np.stack(v) for k, v in rec.items()}
    np.savez(args.out, **rec)
    # term, trunc and rew are absent in a 0-step rollout.
    ended = int((rec["term"] | rec["trunc"]).sum()) if "term" in rec else 0
    nf_rew = int((~np.isfinite(rec["rew"])).sum()) if "rew" in rec else 0
    print(f"saved {args.out}: envs={args.envs} steps={args.steps} "
          f"episodes_ended={ended} "
          f"nonfinite_obs={int((~np.isfinite(rec['obs'])).sum())} "
          f"nonfinite_rew={nf_rew}")


def compare(args):
    a, b = (np.load(p) for p in args.compare)
    if ":" not in args.cols:
        raise SystemExit(f"--cols expects start:end slice, got {args.cols!r}")
    lo, _, hi = args.cols.partition(":")
    cols = slice(int(lo) if lo else None, int(hi) if hi else None)
    for key in sorted(set(a.files) | set(b.files)):
        if key not in a.files or key not in b.files:
            print(f"{key}: only in {args.compare[0] if key in a.files else args.compare[1]}")
            continue
        x, y = a[key], b[key]
        if key == "obs":
            x, y = x[..., cols], y[..., cols]
        if x.shape != y.shape:
            print(f"{key}: shape {x.shape} vs {y.shape}")
            continue
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        print(f"{key}: max|d| = {d.max() if d.size else 0.0:.6g}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="QuadrupedWBC-v0")
    p.add_argument("--config", help="sim config TOML (sim_config_path)")
    p.add_argument("--overlay", help="TOML text layered over --config")
    p.add_argument("--env-kw", action="append", default=[], metavar="key=value")
    p.add_argument("--envs", type=int, default=1)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--policy", help="SB3 checkpoint directory")
    p.add_argument("--out", help=".npz file to write")
    p.add_argument("--compare", nargs=2, metavar=("A.npz", "B.npz"))
    p.add_argument("--cols", default=":", help="obs columns to compare, e.g. 0:54")
    args = p.parse_args()
    if args.compare:
        compare(args)
    elif args.out:
        rollout(args)
    else:
        p.error("--out or --compare is required")


if __name__ == "__main__":
    main()
