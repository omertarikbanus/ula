#!/usr/bin/env python3
"""Train a quadrupedal controller using PPO with EnvPool."""

import argparse
import logging
import json
import signal
from pathlib import Path
import numpy as np
from datetime import datetime

import torch as th
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.utils import LinearSchedule, get_schedule_fn

from common.utils import (
    setup_environment,
    create_policy_kwargs,
    setup_logging,
    create_or_load_model,
    save_model_and_stats,
    find_vecnormalize_wrapper,
)
from common.provenance import provenance
from common.run_record import RunRecord
from common.parallel_ppo import learn_overlapped

# One PyTorch thread unless --torch-threads says otherwise (for speed)
th.set_num_threads(1)

# Lengths of the parts of the WBC environments' observation (RLConstants in
# quadruped_wbc.h): the critic's truth at the end, and one frame of history
# without the bump input and the action; the forces if est_foot or est_body is observed.
PRIVILEGED_DIM = 60
HISTORY_INPUTS, HISTORY_FORCES = 38, 15

MONITOR_INFO_KEYWORDS = ("is_timeout", "is_fall", "force_direction", "force_onset", "force_requested_impulse")


class EpisodeInfoLoggingCallback(BaseCallback):
    """Aggregate VecMonitor episode info fields and log rollout means."""

    def __init__(self, info_keys):
        super().__init__()
        self.info_keys = tuple(info_keys)
        self._values = {key: [] for key in self.info_keys}
        self._saturation = []
        self._directional = {i: [] for i in range(-1, 6)}
        self._timeouts = 0
        self._timeouts_without_onset = 0

    def _on_step(self) -> bool:
        actions = self.locals.get("actions")
        if actions is not None:
            action_limit = np.asarray(self.training_env.action_space.high)
            self._saturation.append(
                float(np.mean(np.abs(actions) >= 0.999 * action_limit)))
        infos = self.locals.get("infos", [])
        for info in infos:
            episode = info.get("episode")
            if not isinstance(episode, dict):
                continue
            direction = int(episode.get("force_direction", -1))
            if direction in self._directional:
                self._directional[direction].append(float(episode.get("is_timeout", 0)))
            if episode.get("is_timeout"):
                self._timeouts += 1
                if float(episode.get("force_onset", -1)) < 0:
                    self._timeouts_without_onset += 1
            for key in self.info_keys:
                value = episode.get(key)
                if value is None:
                    continue
                self._values[key].append(float(value))
        return True

    # A timeout with no latched onset means that episode was never pushed. The
    # WBC policies can cause this on their own -- phase_delta_min is 0, so a
    # low action on the last channel nearly freezes the gait and the onset
    # cycle never arrives -- so a few are expected. A large fraction means the
    # disturbance or phase pipeline needs inspection.
    UNPUSHED_TIMEOUT_LIMIT = 0.10
    UNPUSHED_MIN_SAMPLE = 20

    def _on_rollout_end(self) -> None:
        if self._timeouts:
            fraction = self._timeouts_without_onset / self._timeouts
            self.logger.record("rollout/timeouts", self._timeouts)
            self.logger.record("rollout/timeout_without_onset_fraction", float(fraction))
            if (self._timeouts >= self.UNPUSHED_MIN_SAMPLE
                    and fraction > self.UNPUSHED_TIMEOUT_LIMIT):
                raise RuntimeError(
                    f"{self._timeouts_without_onset}/{self._timeouts} timeouts never "
                    "latched a force onset; those episodes trained with no disturbance. "
                    "Check force delivery and gait/fallback phase advancement.")
            self._timeouts = self._timeouts_without_onset = 0
        if self._saturation:
            self.logger.record("rollout/action_saturation_fraction", float(np.mean(self._saturation)))
            self._saturation.clear()
        names = ["noforce", "fwd", "back", "left", "right", "up", "down"]
        for direction, values in self._directional.items():
            if values:
                name = names[direction + 1]
                self.logger.record(f"rollout/recovery_{name}", float(np.mean(values)))
                self.logger.record(f"rollout/episodes_{name}", len(values))
                values.clear()
        for key, values in self._values.items():
            if values:
                self.logger.record(f"rollout/{key}_mean", float(np.mean(values)))
        self._values = {key: [] for key in self.info_keys}


class ActionStdLoggingCallback(BaseCallback):
    """Log per-channel and min/max policy action std alongside train/std."""

    def _on_rollout_end(self) -> None:
        std = self.model.policy.log_std.detach().exp().cpu().numpy()
        self.logger.record("train/std_min", float(std.min()))
        self.logger.record("train/std_max", float(std.max()))
        for i, value in enumerate(std.flat):
            self.logger.record(f"train/action_std_{i:02d}", float(value))

    def _on_step(self) -> bool:
        return True


class HistoryPredictionCallback(BaseCallback):
    """After every PPO update, train the history encoder to predict the critic's
    privileged inputs (ground, true velocity, foot forces) on the same rollout.

    One pass over the data; the encoder moves at PPO's learning rate. Logs the
    share of each group's variance that is predicted, before the pass.
    """

    BATCH = 1024
    GROUPS = {"ground": slice(0, 45), "velocity": slice(45, 48), "forces": slice(48, 60)}

    def _on_training_start(self) -> None:
        self._encoder = self.model.policy.mlp_extractor.history_encoder
        head = list(self._encoder.predict.parameters())
        body = [p for n, p in self._encoder.named_parameters() if not n.startswith("predict.")]
        self._optimizer = th.optim.Adam([{"params": body, "lr": 0.0}, {"params": head, "lr": 1e-3}])
        self._rng = np.random.default_rng(self.model.seed)

    def _on_rollout_end(self) -> None:
        extractor = self.model.policy.mlp_extractor
        obs = self.model.rollout_buffer.observations
        obs = obs.reshape(-1, obs.shape[-1])
        self._optimizer.param_groups[0]["lr"] = self.model.lr_schedule(
            self.model._current_progress_remaining)
        order = self._rng.permutation(len(obs))
        errors, targets = [], []
        for start in range(0, len(obs), self.BATCH):
            batch = th.as_tensor(obs[order[start:start + self.BATCH]], device=self.model.device)
            target = batch[:, extractor.history_end:]
            error = self._encoder.predict(extractor.encode_history(batch)) - target
            self._optimizer.zero_grad()
            error.square().mean().backward()
            self._optimizer.step()
            errors.append(error.detach().square().mean(0))
            targets.append(target)
        variance = th.cat(targets).var(0) + 1e-8
        explained = 1.0 - th.stack(errors).mean(0) / variance
        for name, part in self.GROUPS.items():
            self.logger.record(f"train/history_explains_{name}", float(explained[part].mean()))

    def _on_step(self) -> bool:
        return True


class LogStdClampCallback(BaseCallback):
    """Project log_std after every optimizer step, including the final update.

    With std_final the ceiling falls linearly from std_max to it over the run.
    """

    def __init__(self, std_min: float, std_max: float, std_final: float = None):
        super().__init__()
        if not 0 < std_min <= std_max or not np.isfinite(std_max):
            raise ValueError("std bounds require 0 < std_min <= std_max < infinity")
        self._hook = None
        self.log_min = float(np.log(std_min))
        self.log_max = float(np.log(std_max))
        if std_final is not None and not std_min <= std_final <= std_max:
            raise ValueError("std_final must be between std_min and std_max")
        self._std_max, self._std_final = std_max, std_final
        # A falling ceiling is meant to be hit.
        self._warned = std_final is not None

    def _clamp(self) -> None:
        log_std = getattr(self.model.policy, "log_std", None)
        if log_std is None:
            if not self._warned:
                logging.warning("policy has no log_std; std clamp inactive")
                self._warned = True
            return
        if self._std_final is not None:
            left = self.model._current_progress_remaining
            self.log_max = float(np.log(
                self._std_final + left * (self._std_max - self._std_final)))
        with th.no_grad():
            if not th.isfinite(log_std).all():
                raise FloatingPointError("non-finite policy log_std")
            before = float(log_std.max())
            log_std.clamp_(min=self.log_min, max=self.log_max)
            if before > self.log_max and not self._warned:
                logging.warning(
                    "action std hit the ceiling (%.4f > %.4f) and was clamped; "
                    "entropy pressure exceeds what the task reward can offset "
                    "-- consider lowering ent_coef.",
                    float(np.exp(before)), float(np.exp(self.log_max)))
                self._warned = True

    def _on_training_start(self) -> None:
        self._clamp()
        self._hook = self.model.policy.optimizer.register_step_post_hook(
            lambda optimizer, args, kwargs: self._clamp())

    def _on_training_end(self) -> None:
        self._clamp()
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def _on_step(self) -> bool:
        return True


class PeriodicCheckpointCallback(BaseCallback):
    """Save model + VecNormalize every `save_freq` timesteps, keeping history.

    For crash recovery (an OOM kill leaves no final model), and for choosing a
    checkpoint by push recovery afterwards: the training reward does not measure
    it. Each save is its own `<path>_ckpt_<steps>`.
    """

    def __init__(self, save_freq, model_save_path):
        super().__init__()
        self.save_freq = int(save_freq)
        self.ckpt_prefix = f"{model_save_path}_ckpt"
        self._next_save = self.save_freq

    def _on_step(self) -> bool:
        if self.save_freq <= 0 or self.num_timesteps < self._next_save:
            return True
        self._next_save = self.num_timesteps + self.save_freq
        save_model_and_stats(
            self.model, f"{self.ckpt_prefix}_{self.num_timesteps}",
            find_vecnormalize_wrapper(self.model.get_env()),
        )
        logging.info("Checkpoint written at %d timesteps", self.num_timesteps)
        return True


def parse_args():
    parser = argparse.ArgumentParser(description="Train a quadrupedal controller using EnvPool and PPO.")
    parser.add_argument("--env-name", type=str, default="QuadrupedWBC-v0",
                        help="EnvPool environment ID")
    parser.add_argument("--sim-config-path", type=str, required=True,
                        help="Path to quadcontrol simulation TOML used by the quadruped envs")
    parser.add_argument("--num-envs", type=int, default=256, help="Number of parallel environments")
    parser.add_argument("--num-threads", type=int, default=0, metavar="N",
                        help="EnvPool worker threads; 0 (default) lets EnvPool "
                             "choose min(num_envs, available CPUs)")
    parser.add_argument("--torch-threads", type=int, default=1, metavar="N",
                        help="Threads per PyTorch operation (default 1, fastest for the "
                             "small networks). With --history-frames use 8, and that "
                             "many fewer --num-threads.")
    parser.add_argument("--parallel-mode", action=argparse.BooleanOptionalAction, default=True,
                        help="Learn from each rollout in a background thread while the "
                             "next rollout is collected; the collecting policy is one "
                             "update behind (default on; --no-parallel-mode selects the "
                             "sequential model.learn loop)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000,
                        help="Total training timesteps")
    parser.add_argument("--tb-log-dir", type=str, required=True,
                        help="TensorBoard log directory")
    parser.add_argument("--model-save-path", type=str, required=True,
                        help="Model save path, without .zip")
    parser.add_argument("--purpose", type=str, default=None,
                        help="One line on why this run exists; goes into RUN.md and runs.md")
    parser.add_argument("--parent", type=str, default=None,
                        help="Earlier run (directory, or name next to this run's directory) "
                             "that RUN.md compares this run against")
    parser.add_argument("--continue-training", action="store_true", default=False, help="Continue training from existing model if available")
    parser.add_argument("--force-new", action="store_true", help="Force start new training even if model exists")
    parser.add_argument("--checkpoint-freq", type=int, default=2_000_000, help="Save a checkpoint every N timesteps as <model-save-path>_ckpt_<steps> (0 disables). Kept for the whole run: checkpoint history cannot be recovered afterwards.")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Override the default learning rate (1e-5)")
    parser.add_argument("--learning-rate-final", type=float, default=None,
                        help="Lower the learning rate linearly to this value over "
                             "--total-timesteps (default: constant). Needs "
                             "--learning-rate.")
    parser.add_argument("--std-max", type=float, default=0.30, metavar="STD",
                        help="Ceiling on the policy action std, applied after every "
                             "optimizer step (default 0.30). Without it a large "
                             "--ent-coef can grow the std without limit while "
                             "approx_kl stays small. 0 disables.")
    parser.add_argument("--std-final", type=float, default=None, metavar="STD",
                        help="Lower the ceiling linearly from --std-max to this value "
                             "over --total-timesteps (default: constant).")
    parser.add_argument("--std-min", type=float, default=0.05, metavar="STD",
                        help="Floor on the policy action std (default 0.05, the "
                             "log_std_init value). Stops entropy collapse.")
    parser.add_argument("--std-init", type=float, default=None, metavar="STD",
                        help="Starting policy action std for a new model "
                             "(default 0.05). legged_gym starts high and lets the policy "
                             "learn it down.")
    parser.add_argument("--target-kl", type=float, default=0.01,
                        help="PPO's target_kl: an update stops early once a minibatch "
                             "exceeds 1.5x this KL (default 0.01). Also applied to a "
                             "resumed model, whose file stores its own value.")
    parser.add_argument("--eval-episodes", type=int, default=100, help="Post-training evaluation episodes; 0 skips (use directional validation).")
    parser.add_argument("--max-episode-steps", type=int, default=None,
                        help="Training horizon in control steps. Defaults: the "
                             "task's registered max_episode_steps -- 1000 for "
                             "QuadrupedWBC (100 Hz, 10 s) and 1001 for "
                             "QuadrupedPD-v1 (50 Hz, 20 s).")
    parser.add_argument("--randomize-init", action="store_true",
                        help="Randomise each episode's initial CONDITION (WBC envs "
                             "only): base x/y, attitude and joint angles are "
                             "perturbed around the configured nominal. Touches no "
                             "command.")
    parser.add_argument("--ent-coef", type=float, default=None,
                        help="Override PPO's entropy coefficient (default 0.01)")
    parser.add_argument("--obs-blocks", type=str, default="",
                        help="QuadrupedWBC-v2/v3 only: comma-separated extra "
                             "observation blocks to populate (default empty).")
    parser.add_argument("--contact-flags", type=str, default="schedule",
                        help="QuadrupedWBC-v2/v3 only: contact flag source "
                             "(default schedule).")
    parser.add_argument("--terrain-max-height", type=float, default=0.0,
                        help="WBC envs: bump height in m of the top terrain "
                             "level; each robot climbs the levels as it walks "
                             "and drops one when it falls (default 0, flat). "
                             "Needs a sim config whose model_path is "
                             "models/go2/scene_rough.xml.")
    parser.add_argument("--terrain-course", action="store_true",
                        help="WBC envs: train on an obstacle course (rough tiles, "
                             "hill, blocks, stairs) whose obstacles get harder per "
                             "robot. Use with envpool_train_course.toml.")
    parser.add_argument("--swing-height-action", action="store_true",
                        help="WBC envs: a 26th action sets the swing height, 0.05 "
                             "to 0.25 m (fixed at 0.10 m without it).")
    parser.add_argument("--bump-reflex", action="store_true",
                        help="WBC envs: the controller steps high for 2 s after a "
                             "front foot bumps into something, and one more "
                             "observation tells the policy how recent that is.")
    parser.add_argument("--privileged-critic", action="store_true",
                        help="WBC envs: only the critic also sees the true ground "
                             "heights around the robot, velocity and foot forces.")
    parser.add_argument("--history-frames", type=int, default=0, metavar="N",
                        help="WBC envs: the policy also sees N past frames of its "
                             "inputs and actions, 40 ms apart, through a small "
                             "convolutional network that learns to predict the "
                             "critic's inputs. Needs --privileged-critic.")
    return parser.parse_args()


def end_like_ctrl_c(signum, frame):
    """Slurm sends SIGTERM at the time limit and on scancel: save the model and
    exit like Ctrl-C. Once only: a second signal must not interrupt the save."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    # Parse command-line arguments
    args = parse_args()
    th.set_num_threads(args.torch_threads)
    # Before anything is written: the run directory holds the earlier run's record.
    if (Path(f"{args.model_save_path}.zip").exists()
            and not (args.force_new or args.continue_training)):
        raise SystemExit(f"{args.model_save_path}.zip already exists: pass --continue-training "
                         "to continue it or --force-new to start over.")
    if ((args.obs_blocks or args.contact_flags != "schedule")
            and args.env_name not in ("QuadrupedWBC-v2", "QuadrupedWBC-v3")):
        raise ValueError(
            "--obs-blocks/--contact-flags require --env-name QuadrupedWBC-v2 "
            f"or QuadrupedWBC-v3, got {args.env_name}")
    if args.history_frames and not args.privileged_critic:
        raise SystemExit("--history-frames needs --privileged-critic")
    if args.learning_rate_final is not None and args.learning_rate is None:
        raise SystemExit("--learning-rate-final needs --learning-rate")
    if args.std_final is not None and not args.std_max:
        raise SystemExit("--std-final needs --std-max")
    # With terrain on, also log the bump height episodes ran on
    # (rollout/terrain_height_mean): the curriculum's progress.
    monitor_keywords = MONITOR_INFO_KEYWORDS + (
        ("terrain_height",) if args.terrain_max_height else ())
    if args.terrain_course:
        monitor_keywords += ("level_rough", "level_hill", "level_blocks", "level_stairs")
    signal.signal(signal.SIGTERM, end_like_ctrl_c)
    env = None
    record = None
    model = None
    status = "crashed"

    # Setup logging
    logger = setup_logging(args.tb_log_dir)
    logging.info("Experiment: quadruped_ppo_experiment")
    logging.info(f"Using EnvPool for environment {args.env_name} with {args.num_envs} envs. Seed: {args.seed}")
    print(f"Using GPU: {th.cuda.is_available()}")
    
    np.random.seed(args.seed)

    try:
        env_config = {}
        if args.env_name.startswith("Quadruped"):
            config_path = Path(args.sim_config_path)
            env_config["sim_config_path"] = str(config_path)
            if args.max_episode_steps is not None:
                env_config["max_episode_steps"] = args.max_episode_steps
            wbc_env = args.env_name.startswith("QuadrupedWBC")
            if args.randomize_init and not wbc_env:
                raise ValueError("--randomize-init is a WBC-env option; "
                                 f"{args.env_name} exposes no such config key")
            if args.randomize_init:
                env_config["wbc_randomize_init"] = True
                logging.info("Initial-condition randomisation enabled "
                             "(base pose and joint angles)")
            if args.env_name in ("QuadrupedWBC-v2", "QuadrupedWBC-v3"):
                env_config["obs_blocks"] = args.obs_blocks
                env_config["contact_flags"] = args.contact_flags
            if args.terrain_max_height:
                if not wbc_env:
                    raise ValueError("--terrain-max-height is a WBC-env option; "
                                     f"{args.env_name} has no terrain")
                env_config["terrain_max_height"] = args.terrain_max_height
            for flag in ("terrain_course", "swing_height_action", "bump_reflex"):
                if getattr(args, flag):
                    if not wbc_env:
                        raise ValueError(f"{flag} is a WBC-env option")
                    env_config[flag] = True
            for key, value in (("history_frames", args.history_frames),
                               ("privileged_observations", args.privileged_critic)):
                if value:
                    if not wbc_env:
                        raise ValueError(f"{key} is a WBC-env option")
                    env_config[key] = value
            if args.num_threads > 0:
                env_config["num_threads"] = args.num_threads
                logging.info("EnvPool worker threads overridden to %d",
                             args.num_threads)
            else:
                logging.info("Using EnvPool's default worker-thread count")
            sources = {}
            def collect_config(path):
                path = path.resolve()
                if str(path) in sources:
                    return
                sources[str(path)] = path.read_text()
                for line in sources[str(path)].splitlines():
                    if line.strip().startswith("%include "):
                        collect_config(path.parent / line.strip().split()[1])
            collect_config(config_path)
            run_dir = Path(args.model_save_path).parent
            run_dir.mkdir(parents=True, exist_ok=True)
            manifest = {"started": datetime.now().isoformat(),
                        "args": vars(args),
                        "config_sources": sources,
                        **provenance(artifacts=run_dir, name="")}
            Path(args.model_save_path + "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            record = RunRecord(run_dir, manifest, args)

        # Create EnvPool environment using our utility function
        env = setup_environment(
            env_name=args.env_name,
            num_envs=args.num_envs,
            seed=args.seed,
            env_config=env_config,
            infos_at_end_only=True,
        )
        
        # Monitor raw rewards before normalization; PPO still trains on normalized rewards.
        env = VecMonitor(env, info_keywords=monitor_keywords)
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=10.0)

        # Create policy kwargs using our utility function
        forces = HISTORY_FORCES * ("est_foot" in args.obs_blocks or "est_body" in args.obs_blocks)
        frame_dim = (HISTORY_INPUTS + forces + args.bump_reflex + env.action_space.shape[0]
                     if args.history_frames else 0)
        actor_obs_dim = (int(env.observation_space.shape[0])
                         - args.history_frames * frame_dim
                         - (PRIVILEGED_DIM if args.privileged_critic else 0))
        policy_kwargs = create_policy_kwargs(actor_obs_dim, args.history_frames, frame_dim)
        if args.std_init is not None:
            if args.std_init <= 0:
                raise SystemExit("--std-init must be positive")
            policy_kwargs["log_std_init"] = float(np.log(args.std_init))

        model, env = create_or_load_model(
            model_save_path=args.model_save_path,
            env=env,
            policy_kwargs=policy_kwargs,
            force_new=args.force_new,
            continue_training=args.continue_training,
            seed=args.seed,
        )

        # create_or_load_model sets FIXED_LEARNING_RATE on new and resumed models.
        if args.learning_rate is not None:
            logging.info("Overriding learning rate: %g", args.learning_rate)
            model.learning_rate = (
                args.learning_rate if args.learning_rate_final is None
                else LinearSchedule(args.learning_rate, args.learning_rate_final, 1.0))
            model.lr_schedule = get_schedule_fn(model.learning_rate)
            for param_group in model.policy.optimizer.param_groups:
                param_group["lr"] = args.learning_rate

        if args.ent_coef is not None:
            logging.info("Overriding ent_coef: %g", args.ent_coef)
            model.ent_coef = args.ent_coef

        model.set_logger(logger)

        logging.info("Starting training...")
        interrupted = False
        # In parallel mode the learner runs the updates, so std logging and
        # clamping belong to it.
        callbacks = [EpisodeInfoLoggingCallback(monitor_keywords)]
        learner_callbacks = [ActionStdLoggingCallback()]
        if args.history_frames:
            learner_callbacks.append(HistoryPredictionCallback())
        if args.std_max and args.std_max > 0:
            learner_callbacks.append(
                LogStdClampCallback(args.std_min, args.std_max, args.std_final))
            logging.info("Action std clamped to [%g, %g] after every optimizer step%s",
                         args.std_min, args.std_max,
                         f", ceiling falling to {args.std_final:g}" if args.std_final else "")
        else:
            logging.warning("Action std clamp DISABLED (--std-max 0); nothing "
                            "bounds log_std during training.")
        if args.checkpoint_freq > 0:
            callbacks.append(
                PeriodicCheckpointCallback(args.checkpoint_freq, args.model_save_path))
        logging.info("Setting target_kl: %g (was %s)", args.target_kl, model.target_kl)
        model.target_kl = args.target_kl
        try:
            if args.parallel_mode:
                logging.info("Parallel mode: each rollout is learned in a background "
                             "thread while the next one is collected (one-update lag)")
                learn_overlapped(
                    model, args.total_timesteps,
                    CallbackList(callbacks),
                    learner_callbacks=learner_callbacks)
            else:
                model.learn(total_timesteps=args.total_timesteps,
                            callback=CallbackList(callbacks + learner_callbacks))
        except KeyboardInterrupt:
            interrupted = True
            logging.info("Training interrupted by user. Saving model...")

        if not args.parallel_mode:
            # The final clamp, also after Ctrl-C; learn_overlapped runs it itself.
            for callback in learner_callbacks:
                callback.on_training_end()
        save_model_and_stats(model, args.model_save_path, env)
        logging.info(f"Model saved at: {args.model_save_path}.zip")
        if interrupted:
            status = "interrupted"
            return

        status = "finished"
        logging.info("Training complete.")

        if args.eval_episodes <= 0:
            return

        # Evaluate on the training env, with fixed statistics and raw rewards.
        env.training = False
        env.norm_reward = False
        mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=args.eval_episodes)
        print(f"EnvPool Evaluation - {args.env_name}")
        print(f"Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if record is not None:
                record.finish(status, model)


if __name__ == "__main__":
    start_time = datetime.now()
    main()
    end_time = datetime.now()
    elapsed_time = (end_time - start_time).total_seconds()
    print(f"Function {main.__name__} took {elapsed_time:.2f} seconds to run.")
