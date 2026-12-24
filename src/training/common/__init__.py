"""
Common utilities for quadruped training and evaluation with EnvPool and PPO.
"""

from .utils import (
    setup_environment,
    create_policy_kwargs,
    setup_logging,
    create_or_load_model,
    save_model_and_stats,
    find_vecnormalize_wrapper,
)
from .evaluation import load_model_and_normalization
