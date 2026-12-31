# Copyright (C) 2026 Ömer Tarık Banuş
"""Bumps of the GPU environment, on the CPU.

  python3 -m pytest --confcutdir=src/rl_env/gpu src/rl_env/gpu/test_ground.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu import ground as G
from gpu.env import GpuEnv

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
