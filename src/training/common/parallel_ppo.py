"""Parallel mode: overlap the PPO update with rollout collection.

``learn_overlapped`` replaces ``PPO.learn``. While the main thread collects
rollout k+1, a worker thread runs ``train()`` on rollout k with a second PPO
object (the learner, an in-memory copy of ``model``). Before rollout k+2 the
main thread waits for that update, copies the learner's policy and optimizer
state into ``model`` and swaps the two rollout buffers. Every rollout is
therefore learned by a policy one update newer than the one that collected it.

The two threads touch disjoint objects. The collector draws random numbers
from torch's global generator (action sampling) and the learner from numpy's
(minibatch shuffle), so runs repeat exactly. ``model`` keeps the env, the
callbacks, the logger and the saves, and always holds a complete, consistent
policy + optimizer state, so checkpoints load with the usual tools.
"""

import copy
import io
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger


def _copy_learner_into(model: PPO, learner: PPO) -> None:
    model.policy.load_state_dict(learner.policy.state_dict())
    # Optimizer.load_state_dict keeps the given state tensors when device and
    # dtype match, so without a copy the learner's next update would keep
    # changing model's optimizer state in place.
    model.policy.optimizer.load_state_dict(copy.deepcopy(learner.policy.optimizer.state_dict()))
    model._n_updates = learner._n_updates


def _train_on_learner_policy(learner: PPO) -> None:
    """Re-anchor the buffer on the learner's policy, then run ``learner.train``.

    The buffer was collected one update ago. Its ``log_probs`` (the PPO ratio,
    clipping and approx_kl denominator) and ``values`` (the value-clipping
    anchor ``old_values``) are recomputed with the current policy, so the first
    minibatch has ratio 1 and KL 0 as in sequential PPO. ``advantages`` and
    ``returns`` stay as computed at collection. The one-update-old data is not
    importance-corrected; acceptable at the learning rates used here.
    Box action spaces only (actions are cast to float32 as SB3's buffer does).
    """
    buffer = learner.rollout_buffer
    obs = buffer.observations.reshape(-1, *buffer.observations.shape[2:])
    actions = buffer.actions.reshape(-1, buffer.actions.shape[-1]).astype(np.float32, copy=False)
    log_probs, values = [], []
    with torch.no_grad():
        for start in range(0, len(obs), learner.batch_size):
            batch_values, batch_log_probs, _ = learner.policy.evaluate_actions(
                buffer.to_torch(obs[start:start + learner.batch_size]),
                buffer.to_torch(actions[start:start + learner.batch_size]))
            log_probs.append(batch_log_probs.cpu().numpy())
            values.append(batch_values.cpu().numpy())
    buffer.log_probs[:] = np.concatenate(log_probs).reshape(buffer.log_probs.shape)
    buffer.values[:] = np.concatenate(values).reshape(buffer.values.shape)
    learner.train()


def _record_learner_metrics(model: PPO, learner: PPO) -> None:
    for key, value in learner.logger.name_to_value.items():
        model.logger.record(key, value, exclude=learner.logger.name_to_excluded.get(key))
    # The learner's logger has no outputs: dump() only clears the values.
    learner.logger.dump()


def _finish(model: PPO, learner: PPO, learner_callbacks: Sequence[BaseCallback]) -> None:
    for learner_callback in learner_callbacks:
        learner_callback.on_training_end()
    _copy_learner_into(model, learner)


def learn_overlapped(
    model: PPO,
    total_timesteps: int,
    callback: Optional[BaseCallback] = None,
    learner_callbacks: Sequence[BaseCallback] = (),
) -> PPO:
    """Train ``model`` like ``model.learn`` with the update overlapped.

    ``callback`` runs on the collecting side, as with ``PPO.learn``.
    ``learner_callbacks`` are bound to the learner (for example an optimizer
    hook such as the action-std clamp, or per-update learner metric logging);
    their ``on_rollout_end`` runs after each completed update before learner
    metrics are copied into ``model``, and their ``on_training_end`` runs
    before the final copy into ``model``.
    """
    total_timesteps, callback = model._setup_learn(total_timesteps, callback, tb_log_name="PPO")
    callback.on_training_start(locals(), globals())

    # Built after every command-line override has been applied to model.
    saved = io.BytesIO()
    model.save(saved)
    saved.seek(0)
    learner = PPO.load(saved, device=model.device)
    learner.set_logger(Logger(folder=None, output_formats=[]))
    for learner_callback in learner_callbacks:
        learner_callback.init_callback(learner)
        learner_callback.on_training_start({}, {})
    if learner_callbacks:
        _copy_learner_into(model, learner)

    iteration = 0
    pending = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo-learner") as executor:
        try:
            while model.num_timesteps < total_timesteps:
                if not model.collect_rollouts(model.env, callback, model.rollout_buffer,
                                              n_rollout_steps=model.n_steps):
                    break
                iteration += 1
                model._update_current_progress_remaining(model.num_timesteps, total_timesteps)
                if pending is not None:
                    pending.result()
                    pending = None
                    for learner_callback in learner_callbacks:
                        learner_callback.on_rollout_end()
                    _record_learner_metrics(model, learner)
                    _copy_learner_into(model, learner)
                model.dump_logs(iteration)
                model.rollout_buffer, learner.rollout_buffer = (
                    learner.rollout_buffer, model.rollout_buffer)
                learner._current_progress_remaining = model._current_progress_remaining
                pending = executor.submit(_train_on_learner_policy, learner)
        except KeyboardInterrupt:
            if pending is not None:
                pending.result()
            _finish(model, learner, learner_callbacks)
            raise
        if pending is not None:
            pending.result()
    _finish(model, learner, learner_callbacks)
    callback.on_training_end()
    return model
