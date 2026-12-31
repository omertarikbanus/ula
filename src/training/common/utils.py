#!/usr/bin/env python3
"""
Utility functions and configuration for training and evaluation.
"""

import os
import logging
import torch as th
import envpool
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.logger import configure

from .asymmetric_policy import AsymmetricActorCriticPolicy
from .vec_adapter import VecAdapter

FIXED_LEARNING_RATE = 1e-5


def setup_environment(env_name, num_envs, seed, env_config=None,
                      infos_at_end_only=False):
    """Set up the environment with proper wrappers."""
    # Create EnvPool environment
    env = envpool.make(
        env_name,
        env_type="gymnasium",
        num_envs=num_envs,
        seed=seed,
        **(env_config or {})
    )

    # Apply VecAdapter
    env = VecAdapter(env, infos_at_end_only)

    return env


def create_policy_kwargs(actor_obs_dim, history_frames=0, history_frame_dim=0):
    """Create policy kwargs for PPO model."""
    return dict(
        actor_obs_dim=actor_obs_dim,
        history_frames=history_frames,
        history_frame_dim=history_frame_dim,
        activation_fn=th.nn.Tanh,
        net_arch=[dict(pi=[256, 128], vf=[256, 128])],
        log_std_init=-3.0,
        full_std=False,          # important
        use_expln=False,
        ortho_init=True,
    )


def create_ppo_model(env, policy_kwargs, seed=None):
    """Create a new PPO model with specified hyperparameters."""
    return PPO(
        policy=AsymmetricActorCriticPolicy,
        env=env,
        # PPO hyper-parameters
        learning_rate=FIXED_LEARNING_RATE,
        clip_range=0.1,
        target_kl=0.01,
        n_steps=512,
        batch_size=1024,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.97,
        max_grad_norm=0.1,
        # The std starts at 0.05 (log_std_init), so the entropy bonus can drive
        # it up faster than the task reward holds it: watch train/std.
        ent_coef=0.01,
        vf_coef=1.0,
        clip_range_vf=0.2,
        policy_kwargs=policy_kwargs,
        seed=seed,
        verbose=1,
    )


def setup_logging(run_dir):
    """Set up logging configuration."""
    os.makedirs(run_dir, exist_ok=True)
    
    logger = configure(
        run_dir,
        format_strings=("stdout", "log", "tensorboard", "csv")
    )
    
    logging.basicConfig(level=logging.INFO)
    return logger


def create_or_load_model(model_save_path, env, policy_kwargs,
                        force_new=False, continue_training=False, seed=None):
    """Create a new model, or with *continue_training* load the one at
    *model_save_path* if it exists; *force_new* wins over it.

    *env* is a VecNormalize; on resume it is rebuilt around the same inner env
    from the saved statistics.
    """
    model_exists = os.path.exists(f"{model_save_path}.zip")
    vecnorm_exists = os.path.exists(f"{model_save_path}_vecnormalize.pkl")

    if model_exists and continue_training and not force_new:
        print(f"Loading existing model from {model_save_path}.zip")
        
        # Load VecNormalize stats if they exist
        if vecnorm_exists:
            print(f"Loading VecNormalize statistics from {model_save_path}_vecnormalize.pkl")
            env = VecNormalize.load(f"{model_save_path}_vecnormalize.pkl", env.venv)
            # continue updating normalisation statistics during training
            env.training = True
            env.norm_reward = True
        else:
            logging.warning(
                "VecNormalize statistics file %s_vecnormalize.pkl not found; "
                "continuing without loading normalization state.",
                model_save_path,
            )
        
        model = PPO.load(f"{model_save_path}.zip", env=env, seed=seed)
        
        print("Model loaded successfully. Continuing training...")
        print(f"Model hyperparameters: {model.policy_kwargs}")
        
        # Update learning rate; also refresh PPO's lr schedule so it is not overwritten
        model.learning_rate = FIXED_LEARNING_RATE
        model.lr_schedule = get_schedule_fn(FIXED_LEARNING_RATE)
        for param_group in model.policy.optimizer.param_groups:
            param_group['lr'] = FIXED_LEARNING_RATE

        # Exploration bounds are configured by the training callback. Loading
        # a checkpoint must not silently change its distribution.
    else:
        print("Creating new model...")
        model = create_ppo_model(env, policy_kwargs, seed=seed)
        print("New model created.")
    
    return model, env


def save_model_and_stats(model, model_save_path, vecnormalize_wrapper=None):
    """Save model and VecNormalize statistics."""
    model.save(model_save_path)
    
    if vecnormalize_wrapper is not None:
        vecnormalize_wrapper.save(f"{model_save_path}_vecnormalize.pkl")
        logging.info(f"VecNormalize statistics saved at: {model_save_path}_vecnormalize.pkl")
    
    logging.info(f"Model saved at: {model_save_path}.zip")


def find_vecnormalize_wrapper(env):
    """Find VecNormalize wrapper in the environment stack."""
    current_env = env
    while hasattr(current_env, 'venv') and not isinstance(current_env, VecNormalize):
        current_env = current_env.venv
    if isinstance(current_env, VecNormalize):
        return current_env
    return None
