"""Policies between the GPU learner and the SB3 files that ULA evaluates:
`<path>.zip` and `<path>_vecnormalize.pkl`."""

import pickle

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ppo import ActorCritic, Normalizer
from common.asymmetric_policy import AsymmetricActorCriticPolicy


def save_sb3(path, learner, env_spec):
    """Write the learner's policy and normalizer as SB3 files.

    env_spec has num_obs and num_actions, as the environment does. Adam's state is
    not saved. n_steps and batch_size are those of train.py, for a continuation on
    the CPU.
    """
    class Spaces(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (env_spec.num_obs,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (env_spec.num_actions,), np.float32)

    # Two environments, so that a rollout is a whole number of minibatches.
    env = VecNormalize(DummyVecEnv([Spaces, Spaces]), clip_obs=Normalizer.CLIP,
                       clip_reward=Normalizer.CLIP, gamma=Normalizer.GAMMA,
                       epsilon=Normalizer.EPSILON)
    for name in ("obs_rms", "ret_rms"):
        ours, theirs = getattr(learner.normalizer, name), getattr(env, name)
        theirs.mean, theirs.var = ours.mean.cpu().numpy(), ours.var.cpu().numpy()
        theirs.count = ours.count
    env.save(f"{path}_vecnormalize.pkl")

    model = PPO(AsymmetricActorCriticPolicy, env, device="cpu", n_steps=512, batch_size=1024,
                learning_rate=learner.learning_rate, n_epochs=learner.n_epochs,
                gamma=learner.gamma, gae_lambda=learner.gae_lambda,
                clip_range=learner.clip_range, clip_range_vf=learner.clip_range_vf,
                ent_coef=learner.ent_coef, vf_coef=learner.vf_coef,
                max_grad_norm=learner.max_grad_norm, target_kl=learner.target_kl,
                policy_kwargs=dict(activation_fn=torch.nn.Tanh, net_arch=dict(pi=[256, 128], vf=[256, 128]),
                                   actor_obs_dim=learner.policy.mlp_extractor.actor_feature_dim))
    model.policy.load_state_dict(learner.policy.state_dict())
    model.num_timesteps = learner.num_timesteps
    model.save(f"{path}.zip")


def load_sb3(path, device="cpu"):
    """Read a policy of either trainer: (ActorCritic, Normalizer).

    The deterministic actions are policy.mean(normalizer.normalize_obs(obs)).clamp(-1, 1),
    where obs may end after the actor's inputs. Policies with a history network have
    other layers and are refused.
    """
    path = str(path).removesuffix(".zip")
    _, parameters, _ = load_from_zip_file(f"{path}.zip", device="cpu", load_data=False)
    weights = parameters["policy"]
    actor_obs, num_obs = (weights[f"mlp_extractor.{net}_net.0.weight"].shape[1]
                          for net in ("policy", "value"))
    policy = ActorCritic(num_obs, len(weights["log_std"]), actor_obs)
    policy.load_state_dict(weights)

    with open(f"{path}_vecnormalize.pkl", "rb") as file:
        saved = pickle.load(file)
    normalizer = Normalizer(num_obs, device)
    for name in ("obs_rms", "ret_rms"):
        ours, theirs = getattr(normalizer, name), getattr(saved, name)
        ours.mean = torch.as_tensor(theirs.mean, dtype=torch.float64, device=device)
        ours.var = torch.as_tensor(theirs.var, dtype=torch.float64, device=device)
        ours.count = float(theirs.count)
    return policy.to(device), normalizer
