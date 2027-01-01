"""The obstacle course, following the ground, the swing-height action and the bump reflex."""
from pathlib import Path

import envpool
import numpy as np
import pytest
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

REPO = Path(__file__).resolve().parents[3]
FLAT = REPO / "src/controller/config/robots/sim/envpool.toml"
COURSE = REPO / "src/controller/config/robots/sim/envpool_train_course.toml"
KINDS = ("rough", "hill", "blocks", "stairs")


def make(config=COURSE, num_envs=4, name="QuadrupedWBC-v0", **kwargs):
    return envpool.make(name, env_type="gymnasium", num_envs=num_envs,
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


def test_each_leg_has_its_own_swing_curve():
    env = make(swing_curve_action=True, sim_config_overlay="[simulation]\nexternal_force_enable = false\n")
    assert env.action_space.shape == (33,)
    obs, _ = env.reset()
    actions, top = np.zeros((4, 33)), np.zeros((4, 4))
    actions[:, 25:29] = [-0.8, 0.8, -0.8, -0.8]
    for t in range(300):
        obs, *_ = env.step(actions)
        if t > 100:
            top = np.maximum(top, obs[:, 38:50].reshape(4, 4, 3)[..., 2] + obs[:, 52:53])
    env.close()
    high = np.median(top, axis=0)
    assert high[1] > high[[0, 2, 3]].max() + 0.08


def walk_with_reflex(model):
    """Bump input and highest foot over the ground, per tick and robot, over 4 s
    of walking at 0.5 m/s with 5 cm steps."""
    overlay = f"""[simulation]
model_path = "{model}"
external_force_enable = false
[rl_command_source]
policy_random_velocity_enabled = false
policy_base_velocity = [0.5, 0.0, 0.0]
"""
    env = make(swing_height_action=True, bump_reflex=True, sim_config_overlay=overlay)
    assert env.observation_space.shape == (55,)
    env.reset()
    actions = np.zeros((4, 26))
    actions[:, 25] = -1.0
    bump, lift = [], []
    for _ in range(400):
        obs, _, terminated, *_ = env.step(actions)
        if terminated.any():
            break
        bump.append(obs[:, 54])
        lift.append((obs[:, 38:50].reshape(4, 4, 3)[..., 2] + obs[:, 52:53]).max(axis=1))
    env.close()
    return np.array(bump), np.array(lift)


def test_a_bump_makes_the_robot_step_high(tmp_path):
    models = REPO / "src/controller/models/go2"
    flat, _ = walk_with_reflex(models / "scene.xml")
    assert len(flat) == 400 and not flat.any()

    for name in ("robot.xml", "meshes"):
        (tmp_path / name).symlink_to(models / name)
    step = '<geom type="box" size="1 2 0.05" pos="2 0 0.05"/>'
    scene = (models / "scene.xml").read_text().replace("<worldbody>", "<worldbody>" + step)
    (tmp_path / "step.xml").write_text(scene)
    bump, lift = walk_with_reflex(tmp_path / "step.xml")
    assert (bump.max(axis=0) > 0.99).all()
    first = (bump > 0).argmax(axis=0)
    for robot, t in enumerate(first):
        assert lift[t:, robot].max() > lift[100:t, robot].max() + 0.05


def test_history_holds_past_inputs_and_actions():
    frames, now, dim = 5, 93 + 1, 38 + 15 + 1 + 26
    env = make(name="QuadrupedWBC-v2", obs_blocks="est_foot,est_body", terrain_course=True,
               swing_height_action=True, bump_reflex=True, history_frames=frames)
    assert env.observation_space.shape == (now + frames * dim,)
    inputs = [*range(1, 9), *range(10, 38), 50, 51, *range(54, 69), 93]
    obs, _ = env.reset()
    past = obs[:, now:].reshape(4, frames, dim)
    assert (past[..., :54] == obs[:, None, inputs]).all() and not past[..., 54:].any()
    rng, seen = np.random.default_rng(0), []
    for _ in range(20):
        action = rng.uniform(-0.2, 0.2, (4, 26))
        obs, _, terminated, truncated, _ = env.step(action)
        assert not (terminated | truncated).any()
        seen.append(np.hstack([obs[:, inputs], action]))
    # 40 ms apart, oldest first, ending with the current tick.
    np.testing.assert_array_equal(obs[:, now:].reshape(4, frames, dim),
                                  np.stack(seen[-1 - 4 * (frames - 1)::4], axis=1))
    assert np.abs(obs[:, 54:69]).max() > 1    # the forces are there
    env.close()


def test_the_new_inputs_change_neither_the_motion_nor_the_old_inputs():
    def walk(**kwargs):
        env = make(terrain_course=True, swing_height_action=True, bump_reflex=True,
                   sim_config_overlay="[rl_command_source]\npolicy_random_seed = 3\n", **kwargs)
        out, rng = [env.reset()[0]], np.random.default_rng(1)
        for _ in range(150):
            out.append(env.step(rng.uniform(-0.3, 0.3, (4, 26)))[0])
        env.close()
        return np.stack(out)
    plain = walk()
    extra = walk(history_frames=3, privileged_observations=True)
    assert extra.shape[-1] == 55 + 3 * 65 + 60
    np.testing.assert_array_equal(extra[..., :55], plain)


def test_the_critic_sees_the_step_ahead(tmp_path):
    models = REPO / "src/controller/models/go2"
    for name in ("robot.xml", "meshes"):
        (tmp_path / name).symlink_to(models / name)
    step = '<geom type="box" size="1 2 0.05" pos="1.45 0 0.05"/>'  # from x = 0.45 m
    scene = (models / "scene.xml").read_text().replace("<worldbody>", "<worldbody>" + step)
    (tmp_path / "step.xml").write_text(scene)
    env = make(privileged_observations=True, sim_config_overlay=f"""[simulation]
model_path = "{tmp_path / 'step.xml'}"
external_force_enable = false
""")
    env.reset()
    obs, *_, info = env.step(np.zeros((4, 25)))
    truth = obs[:, 54:]
    assert truth.shape == (4, 60)
    ground = info["body_height"][:, None, None] - truth[:, :45].reshape(4, 15, 3)
    points = info["x_position"][:, None] + np.linspace(-0.4, 1.0, 15)
    clear = np.abs(points - 0.45) > 0.02
    np.testing.assert_allclose(ground[clear], np.repeat(
        np.where(points > 0.45, 0.1, 0.0)[clear][:, None], 3, axis=1), atol=1e-6)
    np.testing.assert_allclose(truth[:, 45], info["x_velocity"], atol=0.02)
    assert (truth[:, 48:].reshape(4, 4, 3)[..., 2].sum(1) > 20).all()  # feet carry it
    env.close()
