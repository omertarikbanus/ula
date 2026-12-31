"""Small behavioral tests for the EnvPool/SB3 training boundary."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
from common import vec_adapter
from common.asymmetric_policy import AsymmetricActorCriticPolicy
from common.utils import (
    create_or_load_model,
    save_model_and_stats,
    find_vecnormalize_wrapper,
)
import train
from train import LogStdClampCallback


class ToyEnv(gym.Env):
    observation_space = gym.spaces.Box(-100, 100, (2,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.count = 0
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self.count += 1
        return np.ones(2, dtype=np.float32), 3.0, False, self.count == 2, {}


class TrainingContracts(unittest.TestCase):
    def test_parallel_mode_is_the_default(self):
        for argv, expected in (([], True), (["--parallel-mode"], True),
                               (["--no-parallel-mode"], False)):
            with mock.patch.object(sys, "argv", [
                    "train.py", "--sim-config-path", "c.toml", "--tb-log-dir", "tb",
                    "--model-save-path", "m", *argv]):
                self.assertIs(train.parse_args().parallel_mode, expected)

    def test_existing_model_needs_an_explicit_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.zip"
            model.touch()
            argv = ["train.py", "--sim-config-path", "c.toml", "--tb-log-dir", f"{directory}/tb",
                    "--model-save-path", f"{directory}/model"]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(SystemExit, "--continue-training.*--force-new"):
                    train.main()
            self.assertEqual(list(Path(directory).iterdir()), [model])

    def test_timeout_and_terminal_observation_survive_reset(self):
        class Pool:
            def step(self, actions):
                return (np.array([[10., 20.], [11., 21.]], dtype=np.float32),
                        np.ones(2), np.array([False, True]), np.array([True, False]),
                        {"time_out": np.array([1, 0])})

            def reset(self, ids):
                return np.array([[30., 40.]], dtype=np.float32), {}

        adapter = types.SimpleNamespace(venv=Pool(), num_envs=2, actions=np.zeros((2, 1)),
                                        infos_at_end_only=False)
        obs, _, done, info = vec_adapter.VecAdapter.step_wait(adapter)
        np.testing.assert_array_equal(done, [True, True])
        np.testing.assert_array_equal(info[0]["terminal_observation"], [10, 20])
        np.testing.assert_array_equal(info[1]["terminal_observation"], [11, 21])
        self.assertTrue(info[0]["TimeLimit.truncated"])
        self.assertFalse(info[1]["TimeLimit.truncated"])
        self.assertTrue(info[1]["is_fall"])
        obs[:] = 0
        np.testing.assert_array_equal(info[0]["terminal_observation"], [10, 20])

    def test_timeout_follows_env_flag_not_envpool_trunc(self):
        """EnvPool's trunc only counts to max_episode_steps, so a task that
        times out on its own schedule must be read from info["time_out"]."""
        class Pool:
            def step(self, actions):
                # Self-imposed timeout: EnvPool reports it as terminated with
                # trunc False, because its trunc only counts to the limit.
                return (np.zeros((1, 2), dtype=np.float32), np.ones(1),
                        np.array([True]), np.array([False]),
                        {"time_out": np.array([1])})

            def reset(self, ids):
                return np.zeros((1, 2), dtype=np.float32), {}

        adapter = types.SimpleNamespace(venv=Pool(), num_envs=1, actions=np.zeros((1, 1)),
                                        infos_at_end_only=False)
        _, _, _, info = vec_adapter.VecAdapter.step_wait(adapter)
        self.assertTrue(info[0]["is_timeout"])
        self.assertFalse(info[0]["is_fall"])

    def test_infos_at_end_only_drops_nothing_that_training_reads(self):
        class Pool:
            def step(self, actions):  # the first robot reaches the time limit
                return (np.array([[1., 2.], [3., 4.]], dtype=np.float32), np.ones(2),
                        np.array([False, False]), np.array([True, False]),
                        {"time_out": np.array([1, 0]), "terrain_height": np.array([.04, .06])})

            def reset(self, ids):
                return np.zeros((1, 2), dtype=np.float32), {}

        full, short = (vec_adapter.VecAdapter.step_wait(types.SimpleNamespace(
            venv=Pool(), num_envs=2, actions=None, infos_at_end_only=only))[-1]
            for only in (False, True))
        np.testing.assert_equal(short[0], full[0])
        self.assertEqual(short[0]["terrain_height"], .04)
        self.assertTrue(short[0]["TimeLimit.truncated"])
        self.assertEqual(short[1], {})

    def test_privileged_observations_reach_only_the_critic(self):
        observation_space = gym.spaces.Box(
            -np.inf, np.inf, (61,), dtype=np.float32)
        action_space = gym.spaces.Box(-1, 1, (25,), dtype=np.float32)
        policy = AsymmetricActorCriticPolicy(
            observation_space,
            action_space,
            lr_schedule=lambda _: 1e-3,
            actor_obs_dim=54,
            net_arch=dict(pi=[16], vf=[16]),
        )

        actor_layer = policy.mlp_extractor.policy_net[0]
        critic_layer = policy.mlp_extractor.value_net[0]
        self.assertEqual(actor_layer.in_features, 54)
        self.assertEqual(critic_layer.in_features, 61)

        plain = torch.zeros((1, 61), dtype=torch.float32)
        privileged_changed = plain.clone()
        privileged_changed[:, 54:] = torch.arange(1, 8, dtype=torch.float32)
        plain_mean = policy.get_distribution(plain).distribution.mean
        changed_mean = policy.get_distribution(privileged_changed).distribution.mean
        torch.testing.assert_close(plain_mean, changed_mean, rtol=0, atol=0)

        privileged_changed.requires_grad_(True)
        value = policy.predict_values(privileged_changed).sum()
        value.backward()
        self.assertTrue(torch.any(privileged_changed.grad[:, 54:] != 0))

    def test_std_bound_holds_inside_updates_and_after_final_update(self):
        env = DummyVecEnv([ToyEnv])
        model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, n_epochs=4,
                    ent_coef=10, learning_rate=0.1, seed=7)
        callback = LogStdClampCallback(0.05, 0.06)
        observed = []
        # The callback's hook must bound std before the next evaluation.
        original = model.policy.evaluate_actions
        def evaluate(*args, **kwargs):
            observed.append(float(model.policy.log_std.exp().max()))
            return original(*args, **kwargs)
        model.policy.evaluate_actions = evaluate
        model.learn(32, callback=callback)
        self.assertTrue(observed)
        self.assertLessEqual(max(observed), 0.060001)
        self.assertLessEqual(float(model.policy.log_std.exp().max()), 0.060001)
        self.assertIsNone(callback._hook)
        env.close()

    def test_raw_monitor_and_normalization_survive_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "model")
            env = VecNormalize(VecMonitor(DummyVecEnv([ToyEnv])))
            model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, seed=7)
            env.reset()
            env.step(np.zeros((1, 1)))
            _, _, _, infos = env.step(np.zeros((1, 1)))
            self.assertEqual(infos[0]["episode"]["r"], 6.0)
            save_model_and_stats(model, path, env)
            new_env = VecNormalize(VecMonitor(DummyVecEnv([ToyEnv])))
            loaded, new_env = create_or_load_model(path, new_env, {}, continue_training=True, seed=19)
            self.assertEqual(loaded.seed, 19)
            self.assertIsInstance(new_env, VecNormalize)
            self.assertIsInstance(new_env.venv, VecMonitor)
            self.assertNotIsInstance(new_env.venv.venv, VecNormalize)
            self.assertIs(find_vecnormalize_wrapper(new_env), new_env)
            new_env.reset()
            new_env.step(np.zeros((1, 1)))
            _, _, _, infos = new_env.step(np.zeros((1, 1)))
            self.assertEqual(infos[0]["episode"]["r"], 6.0)
            env.close()
            new_env.close()

    def test_invalid_std_bounds_fail_early(self):
        for lo, hi in [(0, .3), (.4, .3), (.05, float("inf"))]:
            with self.assertRaises(ValueError):
                LogStdClampCallback(lo, hi)


if __name__ == "__main__":
    unittest.main()
