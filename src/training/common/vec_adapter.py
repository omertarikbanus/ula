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

    With *infos_at_end_only* the info dictionary of a robot is empty except in
    the last step of its episode, the only one that training reads.
    """
    def __init__(self, venv: EnvPool, infos_at_end_only: bool = False):
        super().__init__(venv)
        self.infos_at_end_only = infos_at_end_only

        # Convert the action space to Gymnasium's Box with float32 (SB3 requires this)
        self.action_space = Box(
            low=venv.action_space.low.astype(np.float32),
            high=venv.action_space.high.astype(np.float32),
            shape=venv.action_space.shape,
            dtype=np.float32,
        )

        # Convert the observation space to float32 as well
        self.observation_space = Box(
            low=venv.observation_space.low.astype(np.float32),
            high=venv.observation_space.high.astype(np.float32),
            shape=venv.observation_space.shape,
            dtype=np.float32,
        )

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
        time_out = info_dict["time_out"]

        # Ensure observations are float32
        obs = np.asarray(obs, dtype=np.float32)

        infos = []
        for i in range(self.num_envs):
            if self.infos_at_end_only and not dones[i]:
                infos.append({})
                continue
            info_i = _per_env_info(info_dict, i)
            is_timeout = bool(dones[i] and time_out[i])
            info_i["TimeLimit.truncated"] = is_timeout
            info_i["is_timeout"] = is_timeout
            info_i["is_fall"] = bool(dones[i] and not is_timeout)
            if dones[i]:
                info_i["terminal_observation"] = obs[i].copy()
                reset_obs = self.venv.reset(np.array([i]))[0]
                obs[i] = np.asarray(reset_obs, dtype=np.float32)
            infos.append(info_i)
        return obs, rewards, dones, infos
