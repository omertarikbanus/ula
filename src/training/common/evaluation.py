#!/usr/bin/env python3
"""
Loading trained PPO models for evaluation.
"""

import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize


def load_model_and_normalization(model_path, env, vecnormalize_path=None):
    """Load the model and handle VecNormalize if present."""
    if not model_path.endswith('.zip'):
        model_path += '.zip'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    
    # Apply VecNormalize if statistics file exists
    if vecnormalize_path and os.path.exists(vecnormalize_path):
        print(f"Loading VecNormalize statistics from: {vecnormalize_path}")
        env = VecNormalize.load(vecnormalize_path, env)
        env.training = False
        env.norm_reward = False  # Don't normalize rewards during evaluation
        print("VecNormalize loaded and configured for evaluation.")
    else:
        if vecnormalize_path:
            print(f"Warning: Specified VecNormalize file not found: {vecnormalize_path}")
        else:
            print("No VecNormalize statistics found. Evaluating without normalization.")
    
    # Apply VecMonitor for episode statistics
    env = VecMonitor(env)
    
    # Load the PPO model
    model = PPO.load(model_path, env=env)
    print("Model loaded successfully.")
    
    return model, env
