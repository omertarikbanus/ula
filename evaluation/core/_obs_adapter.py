#!/usr/bin/env python3
"""Reconcile a checkpoint's observation width with the environment's.

For checkpoints whose width no task id serves. The case this is exact for is a
61-dim checkpoint with an asymmetric critic: dimensions 54-60 are simulator
truth (applied world force x3, foot contacts x4) that only the critic reads.
The actor is `policy_net(features[..., :54])`, so padding the 54-dim env's
observation gives it the same input, and the same action, as a 61-dim env would.

A checkpoint narrower than the env gets the leading dimensions.
"""

from __future__ import annotations

import pickle

import numpy as np
from gymnasium.spaces import Box
from stable_baselines3.common.vec_env import VecEnvWrapper


class ObsWidthAdapter(VecEnvWrapper):
    """Pad or slice observations to `target_dim`.

    Must wrap the raw env BEFORE VecNormalize is applied, so the normaliser
    sees the width its `obs_rms` was fitted on.
    """

    def __init__(self, venv, target_dim: int, pad_value: float = 0.0):
        self.source_dim = int(venv.observation_space.shape[0])
        self.target_dim = int(target_dim)
        self.pad_value = float(pad_value)

        space = venv.observation_space
        if self.target_dim > self.source_dim:
            k = self.target_dim - self.source_dim
            low = np.concatenate([space.low, np.full(k, -np.inf, np.float32)])
            high = np.concatenate([space.high, np.full(k, np.inf, np.float32)])
        else:
            low = space.low[:self.target_dim]
            high = space.high[:self.target_dim]
        super().__init__(
            venv,
            observation_space=Box(low=low.astype(np.float32),
                                  high=high.astype(np.float32),
                                  dtype=np.float32),
        )

    def _adapt(self, obs):
        obs = np.asarray(obs)
        if self.target_dim == self.source_dim:
            return obs
        if self.target_dim < self.source_dim:
            return obs[..., :self.target_dim]
        k = self.target_dim - self.source_dim
        pad = np.full(obs.shape[:-1] + (k,), self.pad_value, dtype=obs.dtype)
        return np.concatenate([obs, pad], axis=-1)

    def reset(self):
        return self._adapt(self.venv.reset())

    def step_wait(self):
        obs, rew, done, infos = self.venv.step_wait()
        # VecNormalize normalises infos[i]["terminal_observation"] too, using
        # the same obs_rms, so a terminal observation left at the source width
        # blows up on the first episode boundary even though the batched
        # observation is fine. Adapt it here for the same reason.
        for info in infos:
            if isinstance(info, dict) and "terminal_observation" in info:
                info["terminal_observation"] = self._adapt(
                    info["terminal_observation"])
        return self._adapt(obs), rew, done, infos


def checkpoint_obs_dim(model_path: str, vecnorm_path: str | None) -> int | None:
    """The observation width a checkpoint expects, or None if undeterminable.

    Read from the VecNormalize statistics when present -- that is the binding
    constraint (a shape mismatch there raises before the policy is ever
    consulted) and it costs one pickle load rather than a full model
    deserialisation. Falls back to the policy's own observation space.
    """
    if vecnorm_path:
        try:
            with open(vecnorm_path, "rb") as fh:
                stats = pickle.load(fh)
            return int(np.asarray(stats.obs_rms.mean).shape[0])
        except Exception:
            pass
    try:
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        dim = int(model.observation_space.shape[0])
        del model
        return dim
    except Exception:
        return None
