"""PPO whose data and arithmetic stay on one torch device.

The algorithm is stable-baselines3's PPO with VecNormalize, as train.py uses
it, for environments that return torch tensors:

    learner = Learner(env.num_envs, env.num_obs, env.num_actions, device)
    learner.start(env.reset())
    while True:
        for _ in range(learner.n_steps):
            learner.record(*env.step(learner.act())[:5])
        learner.update()
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.asymmetric_policy import AsymmetricMlpExtractor


class RunningMeanStd:
    """Mean and variance of everything seen so far (float64, as in SB3)."""

    def __init__(self, shape, device):
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.var = torch.ones(shape, dtype=torch.float64, device=device)
        self.count = 1e-4

    def update(self, batch):
        batch, n = batch.double(), len(batch)
        total = self.count + n
        delta = batch.mean(0) - self.mean
        self.var = (self.var * self.count + batch.var(0, correction=0) * n
                    + delta.square() * self.count * n / total) / total
        self.mean = self.mean + delta * n / total
        self.count = total


class Normalizer:
    """VecNormalize: observations by their mean and std, rewards by the std of
    the discounted return. Both are clipped to +-10."""

    CLIP = 10.0
    EPSILON = 1e-8
    GAMMA = 0.99    # of the return that scales the rewards, not PPO's gamma

    def __init__(self, num_obs, device):
        self.obs_rms = RunningMeanStd((num_obs,), device)
        self.ret_rms = RunningMeanStd((), device)
        self.returns = 0.0

    def normalize_obs(self, obs):
        """Of whole observations, or of the actor's part at their start."""
        n = obs.shape[-1]
        obs = (obs - self.obs_rms.mean[:n]) / (self.obs_rms.var[:n] + self.EPSILON).sqrt()
        return obs.clamp(-self.CLIP, self.CLIP).float()

    def normalize_reward(self, reward, done):
        """Update the statistics with one step's rewards, then scale them."""
        self.returns = self.returns * self.GAMMA + reward
        self.ret_rms.update(self.returns)
        self.returns = self.returns * ~done
        reward = reward / (self.ret_rms.var + self.EPSILON).sqrt()
        return reward.clamp(-self.CLIP, self.CLIP).float()


class ActorCritic(nn.Module):
    """Separate tanh networks for the action mean and the value, and one std per
    action. The inputs are the actor's `actor_obs`, its `history` (frames, numbers per
    frame) and what only the value sees. The parameters have the names of
    AsymmetricActorCriticPolicy."""

    def __init__(self, num_obs, num_actions, actor_obs=None, history=(0, 0), std_init=0.30):
        super().__init__()
        self.mlp_extractor = AsymmetricMlpExtractor(
            num_obs, actor_obs or num_obs, dict(pi=[256, 128], vf=[256, 128]), nn.Tanh, "cpu", *history)
        self.action_net = nn.Linear(128, num_actions)
        self.value_net = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((num_actions,), math.log(std_init)))
        for module, gain in ((self.mlp_extractor, math.sqrt(2)), (self.action_net, 0.01),
                             (self.value_net, 1.0)):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain)
                    nn.init.zeros_(layer.bias)

    def mean(self, obs):
        return self.action_net(self.mlp_extractor.forward_actor(obs))

    def value(self, obs):
        return self.value_net(self.mlp_extractor.forward_critic(obs)).squeeze(-1)

    def log_prob(self, actions, mean):
        z = (actions - mean) / self.log_std.exp()
        return (-0.5 * z.square() - self.log_std - 0.5 * math.log(2 * math.pi)).sum(-1)

    def entropy(self):
        return (self.log_std + 0.5 + 0.5 * math.log(2 * math.pi)).sum()


class Rollout:
    """n_steps x num_envs transitions, in tensors that are never reallocated."""

    def __init__(self, n_steps, num_envs, num_obs, num_actions, device):
        def zeros(*shape):
            return torch.zeros(n_steps, num_envs, *shape, device=device)
        self.obs, self.actions = zeros(num_obs), zeros(num_actions)
        self.rewards, self.values, self.log_probs = zeros(), zeros(), zeros()
        self.advantages, self.returns = zeros(), zeros()
        self.image_values, self.image_log_probs = zeros(), zeros()    # of the mirror images
        self.dones = zeros()    # 1 where the step ended the episode

    def compute_returns(self, last_value, gamma, gae_lambda):
        """Generalized advantage estimation (GAE); last_value follows the last step."""
        next_value, advantage = last_value, 0.0
        for t in reversed(range(len(self.rewards))):
            running = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * running - self.values[t]
            advantage = delta + gamma * gae_lambda * running * advantage
            self.advantages[t] = advantage
            next_value = self.values[t]
        torch.add(self.advantages, self.values, out=self.returns)


class Learner:
    def __init__(self, num_envs, num_obs, num_actions, device, actor_obs=None, history=(0, 0), noise_memory=0.0,
                 mirror=None, n_steps=32, learning_rate=1e-5, batch_size=1024, n_epochs=10, gamma=0.995, gae_lambda=0.97,
                 clip_range=0.1, clip_range_vf=0.2, vf_coef=1.0, ent_coef=0.01,
                 max_grad_norm=0.1, target_kl=0.01, std_init=0.30, std_min=0.05, std_max=0.50):
        if n_steps * num_envs % batch_size:
            raise ValueError(f"n_steps * num_envs = {n_steps * num_envs} must be a multiple of "
                             f"batch_size = {batch_size}")
        if not 0 < std_min <= std_init <= std_max:
            raise ValueError("the action std needs 0 < std_min <= std_init <= std_max")
        device = torch.device(device)
        self.n_steps, self.batch_size, self.n_epochs = n_steps, batch_size, n_epochs
        self.gamma, self.gae_lambda, self.target_kl = gamma, gae_lambda, target_kl
        self.clip_range, self.clip_range_vf = clip_range, clip_range_vf
        self.vf_coef, self.ent_coef, self.max_grad_norm = vf_coef, ent_coef, max_grad_norm
        self.learning_rate = learning_rate
        # Tensors: the CUDA graph keeps plain numbers as they were at its capture.
        self._rate = torch.tensor(float(learning_rate), device=device)
        self._log_std_min = torch.tensor(math.log(std_min), device=device)
        self._log_std_max = torch.tensor(math.log(std_max), device=device)

        self.policy = ActorCritic(num_obs, num_actions, actor_obs, history, std_init).to(device)
        self.normalizer = Normalizer(num_obs, device)
        self.rollout = Rollout(n_steps, num_envs, num_obs, num_actions, device)
        # What share of an action's noise is left a step later, a number or one per action.
        # PPO still counts every step's noise as new, as in Hollenstein et al. (AAAI 2024).
        self._memory = torch.as_tensor(noise_memory, dtype=torch.float32, device=device)
        self._noise = torch.randn((num_envs, num_actions), device=device)
        # (index, sign) of the mirror image of observations and of actions. With it every sample
        # counts twice, the second time as its image, as in Mittal et al. (ICRA 2024).
        self.mirror = mirror
        self.num_timesteps = 0      # robot steps recorded so far
        self._step = 0              # position in the rollout

        on_gpu = device.type == "cuda"
        # eps as in SB3. The fused Adam leaves the weights and its state alone
        # while found_inf is 1; PyTorch's GradScaler uses this to skip steps and
        # here it is the early stop.
        self._ppo_parameters = [p for name, p in self.policy.named_parameters() if ".predict." not in name]
        self.optimizer = torch.optim.Adam(self._ppo_parameters, lr=self._rate, eps=1e-5,
                                          fused=True, capturable=on_gpu)
        encoder = self.policy.mlp_extractor.history_encoder
        self._history_optimizer = encoder and torch.optim.Adam([
            {"params": [*encoder.per_frame.parameters(), *encoder.over_time.parameters()]},
            {"params": encoder.predict.parameters(), "lr": 1e-3}])
        self._stop = self.optimizer.found_inf = torch.zeros((), device=device)
        self._batch = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._stats = torch.zeros(6, device=device)
        self._train_step = None if on_gpu else self._train_minibatch

    # Rollout

    def _images(self, *pair):
        """The mirror images of observations and, if given, of actions."""
        return [x[..., index] * sign for x, (index, sign) in zip(pair, self.mirror)]

    def _observe(self, obs):
        self.normalizer.obs_rms.update(obs)
        if self.mirror:    # the statistics are then their own image, too
            self.normalizer.obs_rms.update(self._images(obs)[0])
        self._obs = self.normalizer.normalize_obs(obs)

    @torch.no_grad()
    def start(self, obs):
        self._observe(obs)

    @torch.no_grad()
    def act(self):
        """Actions for the current observations, clipped to [-1, 1]."""
        mean = self.policy.mean(self._obs)
        self._noise = self._memory * self._noise + (1 - self._memory**2).sqrt() * torch.randn_like(mean)
        actions = mean + self.policy.log_std.exp() * self._noise
        rollout, t = self.rollout, self._step
        rollout.obs[t] = self._obs
        rollout.actions[t] = actions
        rollout.values[t] = self.policy.value(self._obs)
        rollout.log_probs[t] = self.policy.log_prob(actions, mean)
        return actions.clamp(-1, 1)

    @torch.no_grad()
    def record(self, obs, reward, terminated, truncated, final_obs):
        """The environment's answer to act()."""
        done = terminated | truncated
        self._observe(obs)
        reward = self.normalizer.normalize_reward(reward, done)
        # An episode cut by the time limit would have gone on: add the value of
        # its last observation.
        final_value = self.policy.value(self.normalizer.normalize_obs(final_obs))
        reward = torch.where(truncated & ~terminated, reward + self.gamma * final_value, reward)
        self.rollout.rewards[self._step] = reward
        self.rollout.dones[self._step] = done.float()
        self._step += 1
        self.num_timesteps += len(reward)

    # Update

    def set_limits(self, learning_rate, std_max):
        """The learning rate and the largest action std from the next update on."""
        self._rate.fill_(learning_rate)
        self._log_std_max.fill_(math.log(std_max))

    def update(self):
        """Train on the full rollout; returns the means of the losses."""
        with torch.no_grad():
            self.rollout.compute_returns(self.policy.value(self._obs), self.gamma, self.gae_lambda)
            explained = 1 - self.rollout.advantages.var() / self.rollout.returns.var()
            if self.mirror:
                obs, actions = self._images(self.rollout.obs, self.rollout.actions)
                self.rollout.image_values.copy_(self.policy.value(obs))
                self.rollout.image_log_probs.copy_(self.policy.log_prob(actions, self.policy.mean(obs)))
        self._step = 0
        if self._train_step is None:
            self._train_step = self._capture_graph()

        self._stop.zero_()
        epochs = []
        for _ in range(self.n_epochs):
            self._stats.zero_()
            order = torch.randperm(self.rollout.rewards.numel(), device=self._batch.device)
            for batch in order.split(self.batch_size):
                self._batch.copy_(batch)
                self._train_step()
            epochs.append(self._stats.tolist())
            if self._stop.item():
                break

        policy_loss, value_loss, entropy, clip_fraction, _, count = map(sum, zip(*epochs))
        stats = dict(policy_loss=policy_loss / count, value_loss=value_loss / count,
                     entropy=entropy / count, clip_fraction=clip_fraction / count,
                     kl=epochs[-1][4] / epochs[-1][5],      # of the last epoch, as SB3 logs it
                     explained_variance=explained.item(),   # of the returns by the value function
                     std=self.policy.log_std.exp().mean().item())
        if self._history_optimizer:
            stats["history_explains"] = self._train_history()
        if not all(map(math.isfinite, stats.values())):
            raise FloatingPointError(f"non-finite PPO update: {stats}")
        return stats

    def _train_history(self):
        """One pass over the rollout in which the history network learns to predict what only
        the critic sees, as HistoryPredictionCallback of train.py. Returns the share of its
        variance that the network predicted."""
        extractor, obs = self.policy.mlp_extractor, self.rollout.obs.flatten(0, 1)
        self._history_optimizer.param_groups[0]["lr"] = self._rate.item()
        errors = []
        for batch in torch.randperm(len(obs), device=obs.device).split(self.batch_size):
            truth = obs[batch, extractor.history_end:]
            guess = extractor.history_encoder.predict(extractor.encode_history(obs[batch]))
            error = (guess - truth).square().mean()
            self._history_optimizer.zero_grad(set_to_none=False)
            error.backward()
            self._history_optimizer.step()
            errors.append(error.detach() / truth.var(0).mean())
        return 1 - torch.stack(errors).mean().item()

    def _train_minibatch(self):
        """One optimizer step on the transitions in self._batch.

        Reads and writes fixed tensors only and never waits for the device, so
        that it can be captured in a CUDA graph. Once a minibatch has a KL over the
        limit, neither it nor any later one changes the weights.
        """
        rollout, policy = self.rollout, self.policy
        obs, actions, old_values, old_log_probs, advantages, returns = (
            x.flatten(0, 1)[self._batch] for x in (
                rollout.obs, rollout.actions, rollout.values, rollout.log_probs,
                rollout.advantages, rollout.returns))

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        if self.mirror:
            images = (*self._images(obs, actions), rollout.image_values.flatten()[self._batch],
                      rollout.image_log_probs.flatten()[self._batch], advantages, returns)
            obs, actions, old_values, old_log_probs, advantages, returns = map(torch.cat, zip(
                (obs, actions, old_values, old_log_probs, advantages, returns), images))
        log_ratio = policy.log_prob(actions, policy.mean(obs)) - old_log_probs
        ratio = log_ratio.exp()
        clipped_ratio = ratio.clamp(1 - self.clip_range, 1 + self.clip_range)
        policy_loss = -torch.min(advantages * ratio, advantages * clipped_ratio).mean()
        values = old_values + (policy.value(obs) - old_values).clamp(
            -self.clip_range_vf, self.clip_range_vf)
        value_loss = (returns - values).square().mean()
        entropy = policy.entropy()
        loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

        with torch.no_grad():
            kl = (ratio - 1 - log_ratio).mean()
            clip_fraction = ((ratio - 1).abs() > self.clip_range).float().mean()
            self._stats += (1 - self._stop) * torch.stack(
                (policy_loss, value_loss, entropy, clip_fraction, kl, torch.ones_like(kl)))
            self._stop.copy_(torch.maximum(self._stop, (kl > 1.5 * self.target_kl).float()))

        self.optimizer.zero_grad(set_to_none=False)
        loss.backward()
        nn.utils.clip_grad_norm_(self._ppo_parameters, self.max_grad_norm)
        self.optimizer.step()
        with torch.no_grad():
            policy.log_std.clamp_(self._log_std_min, self._log_std_max)

    def _capture_graph(self):
        """_train_minibatch as one ready-made CUDA graph instead of about a hundred
        separately launched kernels. The warm-up creates the gradients and Adam's
        state; with the stop set, it and the capture change no weights."""
        self._stop.fill_(1)
        for _ in range(3):
            self._train_minibatch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._train_minibatch()
        return graph.replay
