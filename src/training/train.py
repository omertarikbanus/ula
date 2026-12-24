#!/usr/bin/env python3
"""
Train a quadrupedal controller using PPO with EnvPool.

This script uses the refactored common modules for better code organization
and reusability between training and evaluation scripts.
"""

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
from stable_baselines3.common.utils import get_schedule_fn

# Import refactored common modules
from common import (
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

# Force PyTorch to use one thread (for speed)
th.set_num_threads(1)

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


class LogStdClampCallback(BaseCallback):
    """Project log_std after every optimizer step, including the final update."""

    def __init__(self, std_min: float, std_max: float):
        super().__init__()
        if not 0 < std_min <= std_max or not np.isfinite(std_max):
            raise ValueError("std bounds require 0 < std_min <= std_max < infinity")
        self._hook = None
        self.log_min = float(np.log(std_min))
        self.log_max = float(np.log(std_max))
        self._warned = False

    def _clamp(self) -> None:
        log_std = getattr(self.model.policy, "log_std", None)
        if log_std is None:
            if not self._warned:
                logging.warning("policy has no log_std; std clamp inactive")
                self._warned = True
            return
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

    Two jobs. Crash recovery: training otherwise only writes on a clean exit or
    KeyboardInterrupt, so an OOM kill (SIGKILL) loses the whole run; resume from
    the highest-numbered file. Checkpoint SELECTION: `ep_rew_mean` is velocity +
    orientation + height + smoothness and prices push recovery not at all, so
    whichever policy happens to be in the .zip when the clock runs out is chosen
    by the clock, not by the metric that gets reported. Beta1 -> Beta3 shows the
    drift is real -- healthy reward curves throughout while undisturbed mean_vx
    fell 0.756 -> 0.656 -> 0.638 and ride height fell to 0.274 m.

    Files are therefore `<path>_ckpt_<steps>`, not one overwritten `<path>_ckpt`:
    history cannot be recovered after the run, so it is kept by default and the
    selection sweep (worst-axis J50 per checkpoint) stays available as a
    post-hoc decision. Disk grows linearly with the run -- ~1 file per
    save_freq steps.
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
    parser.add_argument("--env-name", type=str,
                        default="QuadrupedWBC-v0",
                        help="EnvPool environment ID")
    parser.add_argument("--sim-config-path", type=str,
                        default="/app/src/controller/config/robots/sim/envpool_train_Delta2.toml",
                        help="Path to quadcontrol simulation TOML used by the quadruped envs")
    parser.add_argument("--num-envs", type=int, default=256, help="Number of parallel environments")
    parser.add_argument("--num-threads", type=int, default=0, metavar="N",
                        help="EnvPool worker threads; 0 (default) lets EnvPool "
                             "choose min(num_envs, available CPUs)")
    parser.add_argument("--parallel-mode", action=argparse.BooleanOptionalAction, default=True,
                        help="Learn from each rollout in a background thread while the "
                             "next rollout is collected; the collecting policy is one "
                             "update behind (default on; --no-parallel-mode selects the "
                             "sequential model.learn loop)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000,
                        help="Total training timesteps")
    parser.add_argument("--tb-log-dir", type=str,
                        default="./data/delta2_stage1/tb",
                        help="TensorBoard log directory")
    parser.add_argument("--model-save-path", type=str,
                        default="./data/delta2_stage1/quadruped_ppo_model",
                        help="Model save path")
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
    parser.add_argument("--std-max", type=float, default=0.30, metavar="STD",
                        help="Hard ceiling on the policy action std, re-applied every "
                             "iteration (default 0.30). This is the guard that makes a "
                             "larger --ent-coef safe: without it nothing bounds log_std "
                             "during training (the clamp in create_or_load_model runs "
                             "once, on the resume path only), and data/gamma5_scratch "
                             "reached std 29365 over 120M steps while approx_kl stayed "
                             "~0.005 throughout. 0 disables.")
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
                             "QuadrupedWBC-v0/v1 (100 Hz, 10 s) and 1001 for "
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
    return parser.parse_args()


def end_like_ctrl_c(signum, frame):
    """Slurm sends SIGTERM at the time limit and on scancel: save the model and
    exit like Ctrl-C. Once only: a second signal must not interrupt the save."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    # Parse command-line arguments
    args = parse_args()
    if ((args.obs_blocks or args.contact_flags != "schedule")
            and args.env_name not in ("QuadrupedWBC-v2", "QuadrupedWBC-v3")):
        raise ValueError(
            "--obs-blocks/--contact-flags require --env-name QuadrupedWBC-v2 "
            f"or QuadrupedWBC-v3, got {args.env_name}")
    # With terrain on, also log the bump height episodes ran on
    # (rollout/terrain_height_mean): the curriculum's progress.
    monitor_keywords = MONITOR_INFO_KEYWORDS + (
        ("terrain_height",) if args.terrain_max_height else ())
    signal.signal(signal.SIGTERM, end_like_ctrl_c)
    env = None
    record = None
    model = None
    status = "crashed"

    # Setup logging
    logger = setup_logging(args.tb_log_dir)
    
    logging.basicConfig(level=logging.INFO)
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
        )
        
        # Monitor raw rewards before normalization; PPO still trains on normalized rewards.
        env = VecMonitor(env, info_keywords=monitor_keywords)
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=10.0)

        # Create policy kwargs using our utility function
        observation_dim = int(env.observation_space.shape[0])
        actor_obs_dim = 54 if args.env_name == "QuadrupedWBC-v1" else observation_dim
        policy_kwargs = create_policy_kwargs(actor_obs_dim)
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

        # Applied after create_or_load_model, which pins the rate to
        # FIXED_LEARNING_RATE (1e-5) on both fresh and resumed models. At that
        # rate approx_kl settles near 0.003 against target_kl 0.01, so PPO's own
        # guard never binds and the policy barely leaves its initialisation.
        # target_kl remains the brake when this is raised.
        if args.learning_rate is not None:
            logging.info("Overriding learning rate: %g", args.learning_rate)
            model.learning_rate = args.learning_rate
            model.lr_schedule = get_schedule_fn(args.learning_rate)
            for param_group in model.policy.optimizer.param_groups:
                param_group["lr"] = args.learning_rate

        # At the default 0.05 the entropy bonus outran the policy loss: the
        # action std climbed 0.050 -> 0.275 against the log_std ceiling of 0.30
        # over one 17 M-step run while reward fell, which is divergence rather
        # than exploration.
        if args.ent_coef is not None:
            logging.info("Overriding ent_coef: %g", args.ent_coef)
            model.ent_coef = args.ent_coef

        model.set_logger(logger)

        logging.info("Starting training...")
        interrupted = False
        callbacks = [
            EpisodeInfoLoggingCallback(monitor_keywords),
            ActionStdLoggingCallback(),
        ]
        if args.std_max and args.std_max > 0:
            callbacks.append(LogStdClampCallback(args.std_min, args.std_max))
            logging.info("Action std clamped to [%g, %g] after every optimizer step",
                         args.std_min, args.std_max)
        else:
            logging.warning("Action std clamp DISABLED (--std-max 0); nothing "
                            "bounds log_std during training.")
        if args.checkpoint_freq > 0:
            callbacks.append(
                PeriodicCheckpointCallback(args.checkpoint_freq, args.model_save_path))
        logging.info("Setting target_kl: %g (was %s)", args.target_kl, model.target_kl)
        model.target_kl = args.target_kl
        clamp_callbacks = [c for c in callbacks if isinstance(c, LogStdClampCallback)]
        learner_callbacks = [
            c for c in callbacks
            if isinstance(c, (LogStdClampCallback, ActionStdLoggingCallback))
        ]
        try:
            if args.parallel_mode:
                # Std clamping and logging belong to the learner, which runs the updates.
                logging.info("Parallel mode: each rollout is learned in a background "
                             "thread while the next one is collected (one-update lag)")
                learn_overlapped(
                    model, args.total_timesteps,
                    CallbackList([c for c in callbacks if c not in learner_callbacks]),
                    learner_callbacks=learner_callbacks)
            else:
                episode_info_callback = CallbackList(callbacks)
                model.learn(total_timesteps=args.total_timesteps, callback=episode_info_callback)
        except KeyboardInterrupt:
            interrupted = True
            logging.info("Training interrupted by user. Saving model...")

        if not args.parallel_mode:
            # learn_overlapped runs the final clamp itself and copies the result.
            for callback in clamp_callbacks:
                callback._on_training_end()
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
    
