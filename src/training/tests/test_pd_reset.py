"""The first observation of a QuadrupedPD-v1 episode, and the seed of its noise."""
from pathlib import Path

import envpool
import numpy as np
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

CONFIG = (Path(__file__).resolve().parents[3]
          / "src/controller/config/robots/sim/envpool_train_rudin.toml")
NO_NOISE = """
[simulation]
sensor_noise_enable = false
[state_estimator]
state_source = "truth"
"""


def first_step(seed=0, **kwargs):
    env = envpool.make("QuadrupedPD-v1", env_type="gymnasium", num_envs=16, seed=seed,
                       sim_config_path=str(CONFIG), pd_obs_noise=False,
                       pd_push_robots=False, **kwargs)
    obs, info = env.reset()
    env.close()
    return obs, info


def test_the_first_observation_shows_the_random_start():
    obs, info = first_step(sim_config_overlay=NO_NOISE)
    true = np.stack([info["x_velocity"], info["y_velocity"]], axis=1)
    assert np.abs(true).max() > 0.3  # drawn from +-0.5 m/s; the heading is 0
    np.testing.assert_allclose(obs[:, :2] / 2, true, atol=0.02)
    assert obs[:, 12:24].std(axis=0).min() > 0.02  # and joint angles that differ


def test_the_seed_changes_the_noise_of_the_estimate():
    same_start = dict(pd_randomize_reset=False, pd_randomize_friction=False,
                      pd_fixed_command=True)
    a, b = (first_step(seed, **same_start)[0][:, :9] for seed in (1, 2))
    assert not np.array_equal(a, b)
