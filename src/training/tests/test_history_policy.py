"""The history network, the critic's privileged inputs and the annealed schedules."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import KVWriter, Logger
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv
from common.asymmetric_policy import AsymmetricActorCriticPolicy
from common.parallel_ppo import learn_overlapped
from train import HistoryPredictionCallback, LogStdClampCallback

NOW, FRAMES, FRAME, TRUTH = 6, 40, 5, 60


class Hidden(gym.Env):
    """The truth is a hidden value that only the history shows."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (NOW + FRAMES * FRAME + TRUTH,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def _obs(self):
        value = self.np_random.normal()
        noise = self.np_random.normal(size=NOW).astype(np.float32)
        return np.concatenate([noise, np.full(FRAMES * FRAME, value, np.float32),
                               np.full(TRUTH, value, np.float32)])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        return self._obs(), float(-np.square(action).sum()), False, self.t >= 50, {}


class Rows(KVWriter):
    def __init__(self):
        self.rows = []

    def write(self, key_values, key_excluded, step=0):
        self.rows.append(dict(key_values))

    def close(self):
        pass


def make_model(**kwargs):
    env = DummyVecEnv([Hidden] * 4)
    model = PPO(AsymmetricActorCriticPolicy, env, n_steps=256, batch_size=256, n_epochs=2,
                seed=0, device="cpu", policy_kwargs=dict(
                    actor_obs_dim=NOW, history_frames=FRAMES, history_frame_dim=FRAME,
                    net_arch=dict(pi=[16], vf=[16])), **kwargs)
    rows = Rows()
    model.set_logger(Logger(folder=None, output_formats=[rows]))
    return model, rows.rows


class HistoryPolicyTest(unittest.TestCase):
    def test_actor_reads_the_history_and_critic_the_truth(self):
        policy = make_model()[0].policy
        obs = torch.randn(1, NOW + FRAMES * FRAME + TRUTH, requires_grad=True)
        end = NOW + FRAMES * FRAME
        policy.get_distribution(obs).distribution.mean.sum().backward()
        self.assertTrue((obs.grad[0, :NOW] != 0).all())
        self.assertTrue((obs.grad[0, NOW:end].reshape(FRAMES, FRAME) != 0).any(1).all())
        self.assertFalse(obs.grad[0, end:].any())
        obs.grad = None
        policy.predict_values(obs).sum().backward()
        self.assertTrue((obs.grad[0, :NOW] != 0).all() and (obs.grad[0, end:] != 0).all())
        self.assertFalse(obs.grad[0, NOW:end].any())

    def test_the_history_learns_to_predict_the_truth(self):
        model, rows = make_model(learning_rate=1e-3)
        prediction = HistoryPredictionCallback()
        prediction.BATCH = 64
        learn_overlapped(model, 25 * 1024, learner_callbacks=[prediction])
        explained = [r["train/history_explains_ground"] for r in rows
                     if "train/history_explains_ground" in r]
        self.assertLess(explained[0], 0.5)
        self.assertGreater(explained[-1], 0.9)

    def test_rate_and_noise_fall_to_their_final_values(self):
        model, rows = make_model(learning_rate=LinearSchedule(1e-3, 1e-4, 1.0), ent_coef=1.0)
        model.policy.log_std.data.fill_(float(np.log(0.3)))
        learn_overlapped(model, 10 * 1024,
                         learner_callbacks=[LogStdClampCallback(0.05, 0.3, 0.1)])
        rates = [r["train/learning_rate"] for r in rows if "train/learning_rate" in r]
        self.assertTrue(all(a > b for a, b in zip(rates, rates[1:])))
        self.assertAlmostEqual(rates[0], 9.1e-4, places=6)
        self.assertAlmostEqual(model.policy.optimizer.param_groups[0]["lr"], 1e-4, places=8)
        # The entropy bonus pushes the noise up, so it follows the ceiling.
        self.assertAlmostEqual(model.policy.log_std.exp().max().item(), 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
