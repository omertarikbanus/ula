#!/usr/bin/env python3
"""Smoke test of the installed ula_envs wheel (`make smoke`): step
QuadrupedWBC-v3 with a constant action and check that its output is finite."""

import time

import envpool
import numpy as np
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

ENV_NAME = "QuadrupedWBC-v3"
NUM_ENVS = 4
STEPS = 1000
SIM_CONFIG = "/app/src/controller/config/robots/sim/envpool.toml"


def main():
    env = envpool.make(ENV_NAME, env_type="gymnasium", num_envs=NUM_ENVS,
                       sim_config_path=SIM_CONFIG)
    print(f"{ENV_NAME}: observation {env.observation_space.shape}, "
          f"action {env.action_space.shape}")
    action = np.zeros((NUM_ENVS, *env.action_space.shape), dtype=np.float32)
    action[:, 5:15:3] = 0.5     # the four legs' vertical stance forces
    try:
        env.reset()
        start = time.time()
        for _ in range(STEPS):
            obs, reward, *_ = env.step(action)
            if not (np.isfinite(obs).all() and np.isfinite(reward).all()):
                raise SystemExit(f"{ENV_NAME}: non-finite observation or reward")
        print(f"{STEPS} steps x {NUM_ENVS} envs in {time.time() - start:.1f} s: OK")
    finally:
        env.close()


if __name__ == "__main__":
    main()
