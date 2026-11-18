#!/usr/bin/env python3
"""
VecAdapter for converting EnvPool to Stable-Baselines3-compatible VecEnv.
"""

import numpy as np
from gymnasium.spaces import Box
from stable_baselines3.common.vec_env import VecEnvWrapper
from envpool.python.protocol import EnvPool


def _per_env_info(info_dict, index):
    """Split EnvPool's batched info dict into the values of one environment.

    Every value is a per-env array, except nested dicts such as 1.2.8's
    ``info["players"]`` (itself a dict of per-env arrays), which are indexed
    per env. A value that is neither cannot be attributed to a single env and
    is dropped rather than copied by reference.
    """
    info = {}
    for key, value in info_dict.items():
        if isinstance(value, dict):
            nested = {k: v[index] for k, v in value.items()
                      if isinstance(v, np.ndarray)}
            if nested:
                info[key] = nested
        elif isinstance(value, np.ndarray):
            info[key] = value[index]
    return info


class VecAdapter(VecEnvWrapper):
    """
    Convert an EnvPool gymnasium env to a Stable-Baselines3-compatible VecEnv.
    This adapter takes the number of environments from the pool (read-only in
    EnvPool 1.2.8) and implements step_wait to handle terminal resets,
    attaching terminal observations. Also converts spaces to be SB3-compatible.

    Episode ends are classified as timeout or fall from the env's own
    ``info["time_out"]``: EnvPool's ``trunc`` only fires when the step counter
    reaches max_episode_steps, which misses a task that times out on its own
    schedule (QuadrupedPD-v1's randomised first episode length).
    """
    def __init__(self, venv: EnvPool):
        super().__init__(venv)

        # Convert the action space to Gymnasium's Box with float32 (SB3 requires this)
        self.action_space = Box(
            low=venv.action_space.low.astype(np.float32),
            high=venv.action_space.high.astype(np.float32),
            shape=venv.action_space.shape,
            dtype=np.float32,
        )

        # Convert the observation space to float32 as well
        if isinstance(venv.observation_space, Box):
            self.observation_space = Box(
                low=venv.observation_space.low.astype(np.float32),
                high=venv.observation_space.high.astype(np.float32),
                shape=venv.observation_space.shape,
                dtype=np.float32,
            )
        else:
            # If not a Box space, keep the original (but this might cause issues)
            self.observation_space = venv.observation_space

    def step_async(self, actions: np.ndarray) -> None:
        self.actions = actions

    def reset(self):
        obs = self.venv.reset()[0]
        # Convert observations to numpy array (if not already) and ensure float32
        return np.asarray(obs, dtype=np.float32)

    def seed(self, seed: int = None) -> None:
        # Seeding is set at EnvPool creation.
        pass

    def step_wait(self):
        obs, rewards, terms, truncs, info_dict = self.venv.step(self.actions)
        dones = np.logical_or(terms, truncs)
        time_out = info_dict.get("time_out")

        # Ensure observations are float32
        obs = np.asarray(obs, dtype=np.float32)

        infos = []
        for i in range(self.num_envs):
            info_i = _per_env_info(info_dict, i)
            if time_out is not None:
                is_timeout = bool(dones[i] and time_out[i])
            else:
                is_timeout = bool(truncs[i] and not terms[i])
            info_i["TimeLimit.truncated"] = is_timeout
            info_i["is_timeout"] = is_timeout
            info_i["is_fall"] = bool(dones[i] and not is_timeout)
            if dones[i]:
                info_i["terminal_observation"] = obs[i].copy()
                reset_obs = self.venv.reset(np.array([i]))[0]
                obs[i] = np.asarray(reset_obs, dtype=np.float32)
            infos.append(info_i)
        return obs, rewards, dones, infos
