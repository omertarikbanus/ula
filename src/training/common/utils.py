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
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.logger import configure
from datetime import datetime

from .asymmetric_policy import AsymmetricActorCriticPolicy
from .vec_adapter import VecAdapter

FIXED_LEARNING_RATE = 1e-5


def setup_environment(env_name, num_envs, seed, env_config=None):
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
    env = VecAdapter(env)

    return env


def create_policy_kwargs(actor_obs_dim):
    """Create policy kwargs for PPO model."""
    return dict(
        actor_obs_dim=actor_obs_dim,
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


def setup_logging(run_dir=None):
    """Set up logging configuration."""
    if run_dir is None:
        run_dir = os.path.join("data/tb_logs", datetime.now().strftime("%Y%m%d_%H%M%S"))
    
    os.makedirs(run_dir, exist_ok=True)
    
    logger = configure(
        run_dir,
        format_strings=("stdout", "log", "tensorboard", "csv")
    )
    
    logging.basicConfig(level=logging.INFO)
    return logger


def ask_continue_or_restart(model_path):
    """Ask user whether to continue training or start fresh."""
    while True:
        print(f"\nFound existing model at: {model_path}.zip")
        choice = input("Do you want to (c)ontinue training or start (n)ew? [c/n]: ").lower().strip()
        if choice in ['c', 'continue']:
            return True
        elif choice in ['n', 'new']:
            return False
        else:
            print("Please enter 'c' for continue or 'n' for new.")


def create_or_load_model(model_save_path, env, policy_kwargs,
                        force_new=False, continue_training=False, seed=None):
    """Create a new model or load existing one based on user choice."""
    model_exists = os.path.exists(f"{model_save_path}.zip")
    vecnorm_exists = os.path.exists(f"{model_save_path}_vecnormalize.pkl")
    
    # Determine whether to load existing model
    should_continue = False
    if model_exists:
        if force_new:
            print(f"Found existing model but force_new=True. Starting fresh training.")
            should_continue = False
        elif continue_training:
            print(f"Found existing model and continue_training=True. Continuing training.")
            should_continue = True
        else:
            # Interactive mode - ask user
            should_continue = ask_continue_or_restart(model_save_path)
    
    if should_continue and model_exists:
        print(f"Loading existing model from {model_save_path}.zip")
        
        # Load VecNormalize stats if they exist
        if vecnorm_exists:
            print(f"Loading VecNormalize statistics from {model_save_path}_vecnormalize.pkl")
            monitor_wrapper = env if isinstance(env, VecMonitor) else None
            inner_env = monitor_wrapper.venv if monitor_wrapper is not None else env

            # unwrap existing VecNormalize to avoid double normalisation
            if isinstance(inner_env, VecNormalize):
                base_env = inner_env.venv
            else:
                base_env = inner_env

            vecnormalize_wrapper = VecNormalize.load(f"{model_save_path}_vecnormalize.pkl", base_env)
            # continue updating normalisation statistics during training
            vecnormalize_wrapper.training = True
            vecnormalize_wrapper.norm_reward = True

            if monitor_wrapper is not None:
                monitor_wrapper.venv = vecnormalize_wrapper
                env = monitor_wrapper
            else:
                env = vecnormalize_wrapper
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
