# Copyright (C) 2026 Ömer Tarık Banuş
"""Bumps and obstacle courses of the GPU environment, on the CPU.

  python3 -m pytest --confcutdir=src/rl_env/gpu src/rl_env/gpu/test_ground.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu import ground as G
from gpu.course import EXAM, draw
from gpu.env import GpuEnv, cfg, mjw, robot_model

ROBOTS = 32


def make(speed, max_steps):
    env = GpuEnv(ROBOTS, "cpu", seed=3, terrain_max_height=0.16, max_steps=max_steps, override=dict(
        push_mode=0, command_min=[speed, 0, 0], command_max=[speed, 0, 0]))
    env.reset()
    return env, torch.zeros((ROBOTS, env.num_actions))


def test_robots_walk_on_the_ground_of_their_level():
    env, action = make(0.6, 1000)
    falls = sum(int(env.step(action)[2].sum()) for _ in range(120))
    assert falls <= 1
    contact, terrain = env.data.contact, env.ground.terrain
    n = int(env.data.nacon.numpy()[0])
    on_ground = (contact.geom.numpy()[:n] == terrain).any(1)
    robot, point = contact.worldid.numpy()[:n][on_ground], contact.pos.numpy()[:n][on_ground]
    assert len(set(robot)) > ROBOTS / 2
    heights = env.ground.heights[env.ground.level.numpy()[robot]]
    # From the field's corner, in cells. The diagonal runs from (r, c) to (r + 1, c + 1).
    x, y = ((point - env.ground.place[:, terrain].numpy()[robot])[:, :2] / G.CELL
            + np.array([heights.shape[2] - 1, heights.shape[1] - 1]) / 2).T
    r, c, i = y.astype(int), x.astype(int), np.arange(len(robot))
    a, b = x - c, y - r
    low, high = heights[i, r, c], heights[i, r + 1, c + 1]
    corner = np.where(b >= a, heights[i, r + 1, c], heights[i, r, c + 1])
    surface = (1 - np.maximum(a, b)) * low + np.minimum(a, b) * high + np.abs(a - b) * corner
    # Contact points lie half the depth below the surface; a loaded foot is some mm deep.
    assert np.median(np.abs(point[:, 2] - surface)) < 3e-3


def test_levels():
    env, action = make(0.0, 10)    # commanded to stand, a robot always keeps up
    level = env.ground.level.clone()
    for _ in range(10):
        env.step(action)
    climbed = env.ground.level - level
    assert ((climbed == 1) | (level == G.LEVELS - 1)).all()

    env.ground.level[:] = 4
    fell, timeout, kept_up = torch.zeros((3, ROBOTS), dtype=torch.bool)
    fell[0] = timeout[1] = timeout[2] = kept_up[2] = kept_up[3] = True
    env.ground.next_episode(fell, timeout, kept_up)
    assert env.ground.level[:4].tolist() == [3, 4, 5, 4]


class WholeCourse:
    """All boxes of a course, for MuJoCo."""

    def __init__(self, boxes):
        self.boxes = boxes

    def add_to(self, spec):
        for box in self.boxes:
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=box[:3], size=box[3:6],
                                    quat=[np.cos(box[6] / 2), 0, np.sin(box[6] / 2), 0])


def test_robots_touch_the_course_as_in_mujoco():
    """Robots dropped along an exam course and beyond its end, 0.2 s later: every part is as deep
    in the nearest boxes and the floor as in MuJoCo with the whole course."""
    env = GpuEnv(48, "cpu", seed=3, course=EXAM, override=dict(push_mode=0))
    env.reset()
    env.ground.course[:] = 1
    boxes, _ = draw(10_001)
    model = robot_model(cfg.REPO / "src/controller/models/go2/scene.xml", WholeCourse(boxes))
    data, hit = mujoco.MjData(model), np.zeros(1, np.int32)
    data.qpos[2] = 9
    mujoco.mj_forward(model, data)
    for robot, x in enumerate(np.linspace(0.5, 24, 48)):
        height = 3 - mujoco.mj_ray(model, data, np.array([x, 0, 3.0]), np.array([0, 0, -1.0]), None, 1, -1, hit)
        env.qpos[robot, 0], env.qpos[robot, 2] = x, height + 0.4
    env.robots.call("sense", env.qpos, env.qvel, env.qacc)
    for _ in range(20):
        env.step(torch.zeros((48, env.num_actions)))
    assert env.check() == 0

    env.ground.follow(env.qpos)
    with env._scope():
        for stage in (mjw.kinematics, mjw.com_pos, mjw.collision):
            stage(env.model, env.data)
    n = int(env.data.nacon.numpy()[0])
    contact, touched = env.data.contact, 0
    geoms, worlds, depth = (a.numpy()[:n] for a in (contact.geom, contact.worldid, contact.dist))

    def deepest(geoms, depth, ground):    # of each part of the robot, whose geoms follow the ground's
        parts = {}
        for (a, b), d in zip(geoms, depth):
            if min(a, b) < ground <= max(a, b) and d < -5e-4:
                parts[max(a, b) - ground] = min(d, parts.get(max(a, b) - ground, 0))
        return parts

    for robot in range(48):
        data.qpos[:] = env.qpos[robot].numpy()
        mujoco.mj_forward(model, data)
        theirs = deepest(data.contact.geom, data.contact.dist, 1 + len(boxes))
        ours = deepest(geoms[worlds == robot], depth[worlds == robot], 1 + G.NEAR)
        assert ours.keys() == theirs.keys(), f"robot {robot} at x = {data.qpos[0]:.2f}"
        assert all(abs(ours[part] - theirs[part]) < 1e-4 for part in ours)
        touched += len(ours)
    assert touched > 100


def test_courses_follow_the_level():
    env = GpuEnv(ROBOTS, "cpu", seed=3, course="train")
    env.reset()
    assert (env.ground.course // G.VARIANTS == env.ground.level).all()
    env.ground.follow(env.qpos)
    on_course = env.ground.level > 0
    top = (env.ground.place[..., 2] + env.ground.size[..., 2])[on_course]
    start = (env.ground.place[..., 0] - env.ground.size[..., 0])[on_course]
    assert (top > 0).all() and (start > 0.9).all() and (start.amin(1) < 1.3).all()
    assert (env.ground.place[~on_course, :, 2] < -9).all()


@pytest.mark.parametrize("course", ["train", EXAM])
def test_critic_sees_the_ground_and_the_robot(course):
    """Robots put down all over their courses: under every stance foot the ground is where the
    critic sees it, and its other inputs are the robot's velocity and weight."""
    env = GpuEnv(ROBOTS, "cpu", seed=3, course=course, privileged_critic=True)
    env.reset()
    x = torch.linspace(1, 20, ROBOTS)
    env.qpos[:, 0] = x
    env.qpos[:, 2] = env.ground.height_at(x[:, None] + env.ahead, env.side + 0 * x[:, None]).amax(1) + 0.34
    env.robots.call("sense", env.qpos, env.qvel, env.qacc)
    for _ in range(25):
        obs, _, fell, *_ = env.step(torch.zeros((ROBOTS, env.num_actions)))
    assert obs.shape == (ROBOTS, env.actor_obs + 60)
    n = int(env.data.nacon.numpy()[0])
    contact, feet = env.data.contact, env.part.numpy()
    robot, place, depth = (torch.tensor(a.numpy()[:n]) for a in (contact.worldid, contact.pos, contact.dist))
    world = torch.tensor((feet[contact.geom.numpy()[:n]] == 5).any(1))
    up = torch.tensor(contact.frame.numpy()[:n])[:, 0, 2].abs() > 0.99    # on a top, not at an edge
    at = (depth < -1e-4) & world & up
    seen = env.ground.height_at(*(torch.zeros(ROBOTS, n).index_put((robot[at], at.nonzero()[:, 0]), place[at, k])
                                  for k in (0, 1)))[robot[at], at.nonzero()[:, 0]]
    assert at.sum() > ROBOTS and (seen - place[at, 2]).abs().median() < 3e-3
    speed = obs[:, env.actor_obs + 45:env.actor_obs + 48].norm(dim=1)
    torch.testing.assert_close(speed, env.qvel[:, :3].norm(dim=1), atol=1e-4, rtol=1e-4)
    assert 0.5 * 147 < obs[:, env.actor_obs + 48:].view(-1, 4, 3).sum(1).norm(dim=1).median() < 1.5 * 147


def test_kicks_start_halfway_and_stay_small_on_obstacles():
    env = GpuEnv(ROBOTS, "cpu", seed=3, course="train", total_steps=100)
    env.reset()
    env._kick()
    assert (env.qvel == 0).all()
    env.steps_done, kicks = 100, []    # the end of the run
    for _ in range(3000):
        env.qvel[:] = 0
        env._kick()
        kicks.append(env.qvel[:, :2].norm(dim=1))
    kicks, flat = torch.stack(kicks), env.ground.flat
    assert 0.8 < kicks[:, ~flat].max() <= 1 and 2 < kicks[:, flat].max() <= 3
    assert abs((kicks[:, ~flat] > 0).float().mean() - 1 / 1000) < 4e-4
    assert abs((kicks[:, flat] > 0).float().mean() - 1 / 300) < 2e-3


def test_history_holds_past_inputs_and_actions():
    """As test_course.py of the CPU environment: frames 40 ms apart, oldest first, the last one
    this step's; a robot that starts has always stood as it does."""
    frames = 5
    env = GpuEnv(ROBOTS, "cpu", seed=3, course="train", privileged_critic=True, history_frames=frames,
                 env_name="QuadrupedWBC-v2", obs_blocks="est_foot,est_body", swing_height_action=True)
    size = 38 + 15 + 26
    assert env.history == (frames, size) and env.num_obs == 93 + frames * size + 60
    inputs, seen = [*range(1, 9), *range(10, 38), 50, 51, *range(54, 69)], []
    past = lambda obs: obs[:, 93:93 + frames * size].reshape(ROBOTS, frames, size)
    obs = env.reset()
    assert (past(obs)[..., :53] == obs[:, None, inputs]).all() and not past(obs)[..., 53:].any()
    for _ in range(20):
        action = 0.2 * (2 * torch.rand((ROBOTS, 26)) - 1)
        obs, *_ = env.step(action)
        seen.append(torch.cat([obs[:, inputs], action], 1))
    assert torch.equal(past(obs), torch.stack(seen[-1 - 4 * (frames - 1)::4], 1))

    env.qvel[0, 0] = torch.nan
    obs, _, fell, _, final_obs, _ = env.step(action)
    assert fell.tolist() == [True] + [False] * (ROBOTS - 1)
    assert (past(obs)[0, :, :53] == obs[0, None, inputs]).all() and not past(obs)[0, :, 53:].any()
    assert torch.equal(past(obs)[1:], past(final_obs)[1:])


def test_who_has_passed_the_top_goes_on_in_the_harder_half():
    ground, every = G.Course(1000, 3, "cpu"), torch.ones(1000, dtype=torch.bool)
    ground.level[:] = 10
    ground.next_episode(~every, every, every)
    assert ground.level[~ground.flat].unique().tolist() == [5, 6, 7, 8, 9, 10]
    assert not ground.level[ground.flat].any() and ground.course.max() < len(ground.boxes) == 11 * 64


def test_mirror_image_of_a_trot():
    """Half a gait cycle later, a robot with mirrored actions is the mirror image of one with the
    actions themselves."""
    quiet = dict.fromkeys(("noise_q", "noise_qd", "noise_orientation", "noise_omega"), 0.0)
    env = GpuEnv(4, "cpu", seed=3, env_name="QuadrupedWBC-v3", obs_blocks=",".join(cfg.BLOCKS), course="train",
                 swing_curve_action=True, privileged_critic=True, jitter_start=False,
                 override=quiet | dict(command_min=[.5, 0, 0], command_max=[.5, 0, 0]),
                 sim_config=cfg.CONFIG / "envpool_train_course.toml")
    env.ground.level[:] = 0
    env.ground.move(torch.ones(4, dtype=torch.bool))
    env.reset()
    (inputs, signs), (acts, act_signs) = env.mirror()
    torch.manual_seed(0)
    action = torch.cat((torch.zeros(1, 33), 0.3 * torch.rand(1, 33) - 0.15)) * (torch.arange(33) != 24)
    action = torch.cat((action, action[:, acts] * act_signs))
    seen = torch.stack([env.step(action)[0].clone() for _ in range(200)])[160:]
    one, later, image = seen[:20, :2], seen[20:, :2], seen[20:, 2:][..., inputs] * signs
    limit = 0.2 * (one.flatten(0, 1).amax(0) - one.flatten(0, 1).amin(0)) + 0.005
    unlike, unlike_later = ((one - other).abs().mean((0, 1)) > limit for other in (image, later))
    unlike[9] = False    # the heading keeps what the first step gave it
    assert not unlike.any() and unlike_later.sum() > 60, unlike.nonzero()[:, 0].tolist()
    k = inputs[-60:-15] - (env.num_obs - 60)    # the critic's points on the ground
    assert (env.side[k] == -env.side).all() and (env.ahead[k] == env.ahead).all()


def test_energy_cost():
    """An energy cost takes its share of the motors' mean power from the reward and changes nothing else."""
    rewards, power = [], []
    for cost in (0.0, 1e-3):
        env = GpuEnv(4, "cpu", seed=3, course="train")
        env.energy_cost = cost
        env.reset()
        for _ in range(20):
            env.step(torch.zeros((4, env.num_actions)))
        rewards.append(env.reward.clone())
        power.append(env.effort[:, 0] / 10)    # over 10 physics steps
    assert torch.equal(*power) and (power[0] > 20).all()    # W
    torch.testing.assert_close(rewards[0] - rewards[1], 1e-3 * power[0], atol=1e-5, rtol=0)
