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
        start = np.array([(a + 0.5) * C.MAP_CELL, (b + 0.5) * C.MAP_CELL - half, 2.0])
        depth = mujoco.mj_ray(model, data, start, np.array([0, 0, -1.0]), None, 1, -1, hit)
        assert abs(heights[a, b] - (2.0 - depth if depth >= 0 else 0)) < 1e-4

    top = {C.KINDS[int(k)]: heights[round(x0 / C.MAP_CELL):round(x1 / C.MAP_CELL)].max() for k, x0, x1 in obstacles}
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


def test_exam_scores():
    """Five robots on one course: one crosses, one falls on the last obstacle, one stops on the
    first, one leaves it sideways there, and one falls after it has crossed."""
    exam = C.Exam([10_002] * 5)
    obstacles = exam.obstacles[0]
    first, last, end = C.KINDS[int(obstacles[0, 0])], C.KINDS[int(obstacles[3, 0])], obstacles[3, 2]
    speed, x, y, effort = np.full(5, 0.01), np.zeros(5), np.zeros(5), np.tile([0.1, 12.0, 20.0, 0.0], (5, 1))
    for _ in range(4500):
        x += speed
        x[2] = min(x[2], obstacles[0, 1] + 0.5)
        y[3] = 3.0 if x[3] > obstacles[0, 1] + 0.5 else 0.0
        fell = np.array([False, x[1] > end - 0.5, False, False, x[4] > end + 0.5])
        going = exam.step(x, y, fell, effort)
    results = exam.results()
    assert not going or exam.active.tolist() == [False, False, True, False, False]
    assert (results["crossed"], results["fell"], results["stuck"], results["left"]) == (40, 20, 20, 20)
    assert results["seeds"] == [10_002, 10_002] and results["crossings"] == [2]
    assert results["costs_of_transport"] == [results["cost_of_transport"]] and abs(results["times"][0] - end) < 0.02    # 1 m/s
    passed = {name.split()[0]: counts for name, counts in results["obstacles"].items() if "up" not in name}
    assert passed[first] == [3, 3 if first == "stairs" else 4] and passed[last] == [2, 3]
    # 0.1 J and 12 N^2 m^2 s per step of 0.01 s: 10 W at 1 m/s, and a root mean square of 10 N m.
    assert results["torque_rms"] == 10 and results["torque_peak"] == 20
    assert abs(results["cost_of_transport"] - 10 / (C.ROBOT_KG * 9.81)) < 1e-3
