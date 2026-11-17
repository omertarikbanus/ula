#!/usr/bin/env python3
"""Reconcile a checkpoint's observation width with the environment's.

The Delta line added an asymmetric critic: seven simulator-truth values
(applied world force x3, MuJoCo foot contacts x4) appended at indices 54-60,
raising the env's `kObservationDim` from 54 to 61. The actor never sees them --
`AsymmetricMlpExtractor.forward_actor` is literally
`policy_net(features[..., :54])` -- so a Delta policy's *actions* are a function
of dimensions 0-53 alone. Verified, not assumed: perturbing only 54-60 moves the
action by exactly 0.0.

That makes the widths reconcilable in either direction:

  * a 61-dim checkpoint on a 54-dim env -> pad. The padding is normalised along
    with everything else and then sliced away by the actor, so the actor's input
    is bit-identical to what it would see on a real 61-dim env.
  * a 54-dim checkpoint on a 61-dim env -> slice, before VecNormalize, so the
    normaliser sees the width its statistics were fitted on.

Padding is preferred where there is a choice, because it leaves the simulator
binary untouched: every controller is then measured on the same build, and no
cross-build equivalence has to be argued.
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
