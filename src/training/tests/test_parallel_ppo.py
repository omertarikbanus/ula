"""Behavioral tests for learn_overlapped (PPO update overlapped with collection)."""
import copy
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import KVWriter, Logger
from stable_baselines3.common.vec_env import DummyVecEnv
from common.parallel_ppo import learn_overlapped
from train import ActionStdLoggingCallback, EpisodeInfoLoggingCallback, LogStdClampCallback

N_ENVS, N_STEPS = 4, 32
FOUR_ROUNDS = 4 * N_ENVS * N_STEPS


def make_model(**kwargs):
    env = DummyVecEnv([lambda: gym.make("Pendulum-v1") for _ in range(N_ENVS)])
    model = PPO("MlpPolicy", env, n_steps=N_STEPS, batch_size=64, n_epochs=2,
                seed=0, device="cpu", verbose=0, **kwargs)
    model.set_logger(Logger(folder=None, output_formats=[]))
    return model


class RecordLogs(KVWriter):
    def __init__(self):
        self.rows = []

    def write(self, key_values, key_excluded, step=0):
        self.rows.append((step, dict(key_values), dict(key_excluded)))

    def close(self):
        pass


def logged_model(**kwargs):
    """A model whose logger records every dump into the returned RecordLogs."""
    model, writer = make_model(**kwargs), RecordLogs()
    model.set_logger(Logger(folder=None, output_formats=[writer]))
    return model, writer


def params(model):
    return torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()


class Snapshots(BaseCallback):
    """Store the collecting policy's parameters at the start of every rollout."""

    def __init__(self, interrupt_in_round=None):
        super().__init__()
        self.snaps = []
        self.interrupt_in_round = interrupt_in_round

    def _on_rollout_start(self):
        self.snaps.append(params(self.model))

    def _on_step(self):
        if len(self.snaps) == self.interrupt_in_round:
            raise KeyboardInterrupt
        return True


class OptimizerFrozenDuringCollection(BaseCallback):
    """Count rollouts whose optimizer state changed while collecting.

    Sleeps at rollout end so the concurrent update finishes before comparing.
    """

    def __init__(self):
        super().__init__()
        self.checked = 0
        self.changed = 0
        self._start = None

    def _state(self):
        return copy.deepcopy(self.model.policy.optimizer.state_dict()["state"])

    def _on_rollout_start(self):
        self._start = self._state()

    def _on_rollout_end(self):
        if not self._start:
            return
        time.sleep(0.3)
        now = self._state()
        self.checked += 1
        self.changed += any(not torch.equal(v, now[i][k]) for i, e in self._start.items() for k, v in e.items())

    def _on_step(self):
        return True


def _boom(*args):
    raise RuntimeError("boom")


class RaiseInUpdate(BaseCallback):
    def _on_training_start(self):
        self.model.policy.optimizer.register_step_post_hook(_boom)

    def _on_step(self):
        return True


class LearnOverlapped(unittest.TestCase):
    def test_lag_is_one_update(self):
        model, snapshots = make_model(), Snapshots()
        learn_overlapped(model, FOUR_ROUNDS, snapshots)

        s = snapshots.snaps
        self.assertEqual(len(s), 4)
        self.assertTrue(torch.equal(s[0], s[1]))
        self.assertFalse(torch.equal(s[1], s[2]))
        self.assertFalse(torch.equal(params(model), s[3]))
        self.assertEqual(model.num_timesteps, FOUR_ROUNDS)

    def test_old_log_probs_and_values_come_from_learner_policy(self):
        # The buffer was collected by a policy one update behind; right before
        # train() its log-probs and value anchors must be the learner's own.
        gaps, collected, unchanged = [], [], []
        original_train = PPO.train

        class SnapshotCollected(BaseCallback):
            def _on_rollout_end(self):
                buffer = self.model.rollout_buffer
                collected.append((buffer.advantages.copy(), buffer.returns.copy()))

            def _on_step(self):
                return True

        def checked_train(learner):
            buffer = learner.rollout_buffer
            obs = torch.as_tensor(buffer.observations.reshape(-1, *buffer.obs_shape))
            actions = torch.as_tensor(buffer.actions.reshape(-1, buffer.action_dim))
            with torch.no_grad():
                values, log_probs, _ = learner.policy.evaluate_actions(obs, actions)
            gaps.append((abs(log_probs.numpy() - buffer.log_probs.flatten()).max(),
                         abs(values.numpy().flatten() - buffer.values.flatten()).max()))
            advantages, returns = collected[len(gaps) - 1]
            unchanged.append(np.array_equal(buffer.advantages, advantages)
                             and np.array_equal(buffer.returns, returns))
            original_train(learner)

        model = make_model(learning_rate=1e-2)
        with mock.patch.object(PPO, "train", checked_train):
            learn_overlapped(model, FOUR_ROUNDS, SnapshotCollected())
        self.assertEqual(len(gaps), 4)
        self.assertEqual(unchanged, [True] * 4)
        for log_prob_gap, value_gap in gaps:
            self.assertLess(log_prob_gap, 1e-5)
            self.assertLess(value_gap, 1e-5)

    def test_deterministic(self):
        first, second = make_model(), make_model()
        learn_overlapped(first, FOUR_ROUNDS)
        learn_overlapped(second, FOUR_ROUNDS)
        self.assertTrue(torch.equal(params(first), params(second)))

    def test_model_optimizer_not_changed_during_collection(self):
        check = OptimizerFrozenDuringCollection()
        learn_overlapped(make_model(), FOUR_ROUNDS, check)
        self.assertEqual((check.checked, check.changed), (2, 0))

    def test_learner_error_propagates(self):
        with self.assertRaisesRegex(RuntimeError, "boom"):
            learn_overlapped(make_model(), FOUR_ROUNDS,
                             learner_callbacks=[RaiseInUpdate()])

    def test_interrupt_syncs(self):
        model, snapshots = make_model(), Snapshots(interrupt_in_round=3)
        with self.assertRaises(KeyboardInterrupt):
            learn_overlapped(model, FOUR_ROUNDS, snapshots)
        self.assertEqual(len(snapshots.snaps), 3)
        self.assertFalse(torch.equal(params(model), snapshots.snaps[2]))

    def test_std_clamp_reaches_every_rollout_and_final_model(self):
        # log_std_init 0 starts above the window, -3 starts below it.
        for log_std_init in (0.0, -3.0):
            stds = []

            class RecordStd(BaseCallback):
                def _on_rollout_start(self):
                    stds.append(self.model.policy.log_std.detach().exp().clone())

                def _on_step(self):
                    return True

            model = make_model(policy_kwargs={"log_std_init": log_std_init})
            learn_overlapped(model, FOUR_ROUNDS, RecordStd(),
                             learner_callbacks=[LogStdClampCallback(0.05, 0.06)])
            stds.append(model.policy.log_std.detach().exp())
            self.assertEqual(len(stds), 5)
            for std in stds:
                self.assertGreaterEqual(float(std.min()), 0.05 - 1e-6)
                self.assertLessEqual(float(std.max()), 0.06 + 1e-6)

    def test_saved_model_complete_and_resumes(self):
        model = make_model()
        learn_overlapped(model, FOUR_ROUNDS)
        self.assertEqual(model._n_updates, 8)
        self.assertGreater(len(model.policy.optimizer.state), 0)

        with tempfile.TemporaryDirectory() as tmp:
            model.save(Path(tmp) / "model")
            loaded = PPO.load(Path(tmp) / "model", env=model.get_env(), device="cpu")
        self.assertTrue(torch.equal(params(loaded), params(model)))
        exp_avg = lambda m: m.policy.optimizer.state_dict()["state"][0]["exp_avg"]
        self.assertTrue(torch.equal(exp_avg(loaded), exp_avg(model)))
        self.assertEqual(loaded._n_updates, 8)

        writer = RecordLogs()
        loaded.set_logger(Logger(folder=None, output_formats=[writer]))
        learn_overlapped(loaded, FOUR_ROUNDS)
        self.assertEqual(loaded._n_updates, 16)
        self.assertEqual([kv["train/n_updates"] for _, kv, _ in writer.rows if "train/n_updates" in kv],
                         [10, 12, 14])

    def test_metric_exclude_flags_copied(self):
        model, writer = logged_model()
        learn_overlapped(model, FOUR_ROUNDS)

        update_rows = [(kv, ex) for _, kv, ex in writer.rows if "train/n_updates" in kv]
        self.assertEqual([kv["train/n_updates"] for kv, _ in update_rows], [2, 4, 6])
        for _, ex in update_rows:
            self.assertIn("tensorboard", ex["train/n_updates"])
            self.assertNotIn("tensorboard", ex["train/loss"])

    def test_no_temp_logger_dir_created(self):
        tmp = Path(tempfile.gettempdir())
        before = set(tmp.glob("SB3-*"))
        learn_overlapped(make_model(), FOUR_ROUNDS)
        after = set(tmp.glob("SB3-*"))
        self.assertEqual(after - before, set())

    def test_action_std_metrics_match_train_std(self):
        keys = ("train/std_min", "train/std_max", "train/action_std_00")

        def check(kv):
            for key in keys:
                self.assertAlmostEqual(kv[key], kv["train/std"], places=6)

        model, writer = logged_model(learning_rate=1e-2)
        learn_overlapped(model, FOUR_ROUNDS, EpisodeInfoLoggingCallback(()),
                         learner_callbacks=[ActionStdLoggingCallback()])
        std_rows = [kv for _, kv, _ in writer.rows if "train/std" in kv]
        self.assertEqual(len(std_rows), 3)
        self.assertGreater(len({round(r["train/std"], 6) for r in std_rows}), 1)
        for kv in std_rows:
            check(kv)

        # Default mode still logs train/std_* on every rollout and matches train/std.
        model, writer = logged_model(learning_rate=1e-2)
        model.learn(FOUR_ROUNDS,
                    callback=CallbackList([EpisodeInfoLoggingCallback(()), ActionStdLoggingCallback()]))
        self.assertEqual(len(writer.rows), 4)
        for _, kv, _ in writer.rows:
            for key in keys:
                self.assertIn(key, kv)
            if "train/std" in kv:
                check(kv)


if __name__ == "__main__":
    unittest.main()
