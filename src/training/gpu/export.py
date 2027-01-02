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


def widths(weights):
    return [len(weights[f"mlp_extractor.policy_net.{layer}.weight"]) for layer in (0, 2)]


def unfold(policy):
    """The weights of a policy. One with a mirror becomes an ordinary one with layers twice as
    wide: one half sees the observation, the other its image."""
    weights = policy.state_dict()
    if not policy.mirror:
        return weights
    see, act = (torch.diag(sign)[:, index] for index, sign in policy.mirror)    # as matrices
    for net, out, turn in (("policy_net", "action_net", act), ("value_net", "value_net", torch.ones_like(act[:1, :1]))):
        (own, shift), (deep, deep_shift), (last, last_shift) = (
            (weights[f"{layer}.weight"], weights[f"{layer}.bias"])
            for layer in (f"mlp_extractor.{net}.0", f"mlp_extractor.{net}.2", out))
        n = own.shape[1]
        for layer, weight, bias in (
                (f"mlp_extractor.{net}.0", torch.cat((own, own @ see[:n, :n])), shift.repeat(2)),
                (f"mlp_extractor.{net}.2", torch.block_diag(deep, deep), deep_shift.repeat(2)),
                (out, torch.cat((last, turn @ last), 1) / 2, (last_shift + turn @ last_shift) / 2)):
            weights |= {f"{layer}.weight": weight, f"{layer}.bias": bias}
    return weights


def fold(weights):
    """The half of unfold()'s weights that sees the observation itself: with the mirror it is as
    good as the whole. Other weights stay as they are."""
    half = dict(weights)
    for net, out in (("policy_net", "action_net"), ("value_net", "value_net")):
        first, second = f"mlp_extractor.{net}.0", f"mlp_extractor.{net}.2"
        deep = weights[f"{second}.weight"]
        rows, columns = deep.shape[0] // 2, deep.shape[1] // 2
        if deep[:rows, columns:].any():
            return weights
        half |= {f"{second}.weight": deep[:rows, :columns], f"{second}.bias": weights[f"{second}.bias"][:rows],
                 f"{out}.weight": 2 * weights[f"{out}.weight"][:, :rows],
                 **{f"{first}.{name}": weights[f"{first}.{name}"][:columns] for name in ("weight", "bias")}}
    return half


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

    weights = unfold(learner.policy)
    extractor = learner.policy.mlp_extractor
    encoder = extractor.history_encoder
    model = PPO(AsymmetricActorCriticPolicy, env, device="cpu", n_steps=512, batch_size=1024,
                learning_rate=learner.learning_rate, n_epochs=learner.n_epochs,
                gamma=learner.gamma, gae_lambda=learner.gae_lambda,
                clip_range=learner.clip_range, clip_range_vf=learner.clip_range_vf,
                ent_coef=learner.ent_coef, vf_coef=learner.vf_coef,
                max_grad_norm=learner.max_grad_norm, target_kl=learner.target_kl,
                policy_kwargs=dict(activation_fn=torch.nn.Tanh, net_arch=dict(pi=widths(weights), vf=widths(weights)),
                                   actor_obs_dim=extractor.actor_feature_dim,
                                   history_frames=encoder.frames if encoder else 0,
                                   history_frame_dim=encoder.frame_dim if encoder else 0))
    model.policy.load_state_dict(weights)
    model.num_timesteps = learner.num_timesteps
    model.save(f"{path}.zip")


def load_sb3(path, device="cpu"):
    """Read a policy of either trainer: (ActorCritic, Normalizer).

    The deterministic actions are policy.mean(normalizer.normalize_obs(obs)).clamp(-1, 1),
    where obs may end before the inputs that only the critic sees.
    """
    path = str(path).removesuffix(".zip")
    _, parameters, _ = load_from_zip_file(f"{path}.zip", device="cpu", load_data=False)
    weights = parameters["policy"]
    with open(f"{path}_vecnormalize.pkl", "rb") as file:
        saved = pickle.load(file)
    num_obs = len(saved.obs_rms.mean)
    actor_obs, critic_obs = (weights[f"mlp_extractor.{net}_net.0.weight"].shape[1]
                             for net in ("policy", "value"))
    history = (0, 0)
    if num_obs > critic_obs:    # the critic does not see the history, the actor its 32 numbers
        frame = weights["mlp_extractor.history_encoder.per_frame.0.weight"].shape[1]
        actor_obs, history = actor_obs - 32, ((num_obs - critic_obs) // frame, frame)
    policy = ActorCritic(num_obs, len(weights["log_std"]), actor_obs, history, widths=widths(weights))
    policy.load_state_dict(weights)
    normalizer = Normalizer(num_obs, device)
    for name in ("obs_rms", "ret_rms"):
        ours, theirs = getattr(normalizer, name), getattr(saved, name)
        ours.mean = torch.as_tensor(theirs.mean, dtype=torch.float64, device=device)
        ours.var = torch.as_tensor(theirs.var, dtype=torch.float64, device=device)
        ours.count = float(theirs.count)
    return policy.to(device), normalizer
