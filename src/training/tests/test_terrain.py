"""Bumpy ground with per-robot levels, and the est_leg input of QuadrupedWBC-v3."""
from pathlib import Path

import envpool
import numpy as np
import pytest
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "src/controller/config/robots/sim/envpool.toml"
ROUGH = REPO / "src/controller/models/go2/scene_rough.xml"


def rough(speed):
    return f"""
[simulation]
model_path = "{ROUGH}"
[rl_command_source]
policy_random_velocity_enabled = false
policy_base_velocity = [{speed}, 0.0, 0.0]
"""


def levels_seen(speed, episodes=4, steps=20):
    """Bump heights of env 0's episodes, in order, standing on zero actions."""
    env = envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=2, seed=0,
                       sim_config_path=str(CONFIG), sim_config_overlay=rough(speed),
                       terrain_max_height=0.16, max_episode_steps=steps)
    _, info = env.reset()
    seen = [float(info["terrain_height"][0])]
    for _ in range(episodes * (steps + 1)):
        _, _, _, _, info = env.step(np.zeros((2, 25)))
        if info["terrain_height"][0] != seen[-1]:
            seen.append(float(info["terrain_height"][0]))
    env.close()
    return seen


def test_a_robot_that_keeps_up_climbs_one_level_per_episode():
    # Commanded to stand, it always covers half the commanded distance.
    np.testing.assert_allclose(levels_seen(0.0)[:4], [0.0, 0.02, 0.04, 0.06])


def test_a_robot_that_lags_stays_on_flat_ground():
    # 0.2 m in 0.2 s from a standstill is out of reach.
    assert levels_seen(2.0) == [0.0]


def test_terrain_needs_a_scene_that_holds_it():
    with pytest.raises((RuntimeError, ValueError), match="height field named 'terrain'"):
        envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=1,
                     sim_config_path=str(CONFIG), terrain_max_height=0.1)
    with pytest.raises((RuntimeError, ValueError), match="exceeds the range"):
        envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=1,
                     sim_config_path=str(CONFIG), sim_config_overlay=rough(0.0),
                     terrain_max_height=0.5)


def test_v3_appends_the_per_leg_estimate_in_the_body_frame():
    env = envpool.make("QuadrupedWBC-v3", env_type="gymnasium", num_envs=2, seed=0,
                       sim_config_path=str(CONFIG), obs_blocks="est_leg")
    obs, _ = env.reset()
    assert obs.shape == (2, 105)
    for _ in range(30):
        obs, _, _, _, info = env.step(np.zeros((2, 25)))
        block = obs[:, 93:].reshape(2, 4, 3)
        # A rotation keeps each leg's force magnitude, unless the block clamped
        # a component at 500 N (transients after reset reach that).
        free = (np.abs(block) < 500.0).all(axis=-1)
        np.testing.assert_allclose(
            np.linalg.norm(block, axis=-1)[free],
            np.linalg.norm(info["leg_force_est"].reshape(2, 4, 3), axis=-1)[free],
            rtol=1e-4, atol=1e-3)
    assert np.abs(obs[:, 93:]).max() > 10.0  # live: the legs carry the robot
    env.close()


def test_est_leg_is_zero_unless_selected_and_v2_is_unchanged():
    env = envpool.make("QuadrupedWBC-v3", env_type="gymnasium", num_envs=1, seed=0,
                       sim_config_path=str(CONFIG), obs_blocks="true_foot")
    obs, _ = env.reset()
    for _ in range(10):
        obs, *_ = env.step(np.zeros((1, 25)))
    assert not obs[:, 93:].any() and obs[:, 81:93].any()
    env.close()
    env = envpool.make("QuadrupedWBC-v2", env_type="gymnasium", num_envs=1,
                       sim_config_path=str(CONFIG))
    assert env.reset()[0].shape == (1, 93)
    env.close()
    with pytest.raises((RuntimeError, ValueError), match="est_leg needs QuadrupedWBC-v3"):
        envpool.make("QuadrupedWBC-v2", env_type="gymnasium", num_envs=1,
                     sim_config_path=str(CONFIG), obs_blocks="est_leg")
