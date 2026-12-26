"""The obstacle course, following the ground, and the swing-height action."""
from pathlib import Path

import envpool
import numpy as np
import pytest
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

REPO = Path(__file__).resolve().parents[3]
FLAT = REPO / "src/controller/config/robots/sim/envpool.toml"
COURSE = REPO / "src/controller/config/robots/sim/envpool_train_course.toml"
KINDS = ("rough", "hill", "blocks", "stairs")


def make(config=COURSE, num_envs=4, **kwargs):
    return envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=num_envs,
                        seed=0, sim_config_path=str(config), **kwargs)


def test_levels_start_at_zero_and_only_move_on_obstacles():
    # Episodes of 0.2 s end before the first obstacle: no level may change.
    env = make(terrain_course=True, max_episode_steps=20)
    env.reset()
    for _ in range(100):
        info = env.step(np.zeros((4, 25)))[-1]
        assert not any(info["level_" + kind].any() for kind in KINDS)
    env.close()


def test_the_course_needs_its_scene():
    with pytest.raises((RuntimeError, ValueError), match="scene_course.xml"):
        make(FLAT, terrain_course=True)
    with pytest.raises((RuntimeError, ValueError), match="exclude each other"):
        make(terrain_course=True, terrain_max_height=0.1)


def highest_foot(action):
    """Highest a foot gets over the ground in 3 s of walking on the flat."""
    overlay = "[simulation]\nexternal_force_enable = false\n"
    env = make(swing_height_action=True, sim_config_overlay=overlay)
    assert env.action_space.shape == (26,)
    obs, _ = env.reset()
    actions = np.zeros((4, 26))
    actions[:, 25] = action
    top = 0.0
    for t in range(300):
        obs, *_ = env.step(actions)
        if t > 100:
            feet = obs[:, 38:50].reshape(4, 4, 3)[..., 2] + obs[:, 52:53]
            top = max(top, float(np.median(feet.max(axis=1))))
    env.close()
    return top


def test_the_swing_height_action_lifts_the_feet():
    assert highest_foot(0.5) > highest_foot(-0.5) + 0.05
