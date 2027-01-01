# Copyright (C) 2026 Ömer Tarık Banuş
"""The drawing of the obstacle courses.

  python3 -m pytest --confcutdir=src/rl_env/gpu src/rl_env/gpu/test_course.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu import course as C


def test_heights_are_those_of_the_scene():
    """A repeating course against MuJoCo's rays from above, and its tops against the design."""
    half = 1.6
    boxes, obstacles = C.draw(5, half_width=half, repeat=True)
    heights = C.height_map(boxes, half)
    # Three periods side by side, so that the blocks that reach over the edge are there.
    copies = np.concatenate([boxes + np.array([0, k * 2 * half, 0, 0, 0, 0, 0]) for k in (-1, 0, 1)])
    model = mujoco.MjModel.from_xml_string(C.add_to_scene(copies, "<mujoco><worldbody></worldbody></mujoco>"))
    data, hit = mujoco.MjData(model), np.zeros(1, np.int32)
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, heights.shape[0], 2000), rng.integers(0, heights.shape[1], 2000)
    for a, b in zip(i, j):
        start = np.array([(a + 0.5) * C.CELL, (b + 0.5) * C.CELL - half, 2.0])
        depth = mujoco.mj_ray(model, data, start, np.array([0, 0, -1.0]), None, 1, -1, hit)
        assert abs(heights[a, b] - (2.0 - depth if depth >= 0 else 0)) < 1e-4

    top = {C.KINDS[int(k)]: heights[round(x0 / C.CELL):round(x1 / C.CELL)].max() for k, x0, x1 in obstacles}
    assert 0.155 < top["rough"] <= 0.16 and 0.19 < top["blocks"] <= 0.20
    assert abs(top["stairs"] - 0.90) < 1e-9 and abs(top["hill"] - 2 * np.tan(np.radians(20))) < 1e-9
    gaps = obstacles[:, 1] - np.concatenate([[0], obstacles[:-1, 2]])
    np.testing.assert_allclose(gaps, C.GAP)


def test_levels():
    hard, easy = C.draw(3)[0], C.draw(3, level=4)[0]
    upright = hard[:, 6] == 0
    flat = upright & (hard[:, 3] != 0.5)    # not the hill's top: its angle is halved, not its height
    np.testing.assert_allclose(easy[flat, 2], hard[flat, 2] / 2)
    np.testing.assert_allclose(easy[~upright, 6], hard[~upright, 6] / 2)
    assert len(C.draw(3, level=0)[0]) == 0
    np.testing.assert_array_equal(C.draw(3)[0], hard)
