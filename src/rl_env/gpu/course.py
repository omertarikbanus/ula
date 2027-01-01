# Copyright (C) 2026 Ömer Tarık Banuş
"""The obstacle course: four obstacles in a row along +x, built from boxes.

  rough   3.2 m  tiles of 16 cm, each up to 16 cm high
  hill    5 m    20 degrees up over 2 m, 1 m top, down again
  blocks  3.6 m  overlapping blocks of 25-60 cm, 5-20 cm high
  stairs  4.6 m  six 15 cm steps with 30 cm treads, 1.6 m top, down again

Draws the courses for training on the GPU and for the exam in both simulators. Needs only NumPy.
"""
import numpy as np

KINDS = ("rough", "hill", "blocks", "stairs")
LENGTH = (3.2, 5.0, 3.6, 4.6)    # m
GAP = 1.0                        # m of level ground before each obstacle
TOP = 8                          # the hardest level
TILE, CELL = 0.16, 0.05          # m, of the rough tiles and of height_map()


def draw(seed, level=TOP, half_width=3.04, repeat=False):
    """A course with its obstacles in random order: its boxes [n, 7], as centre x y z, half sizes
    x y z and pitch, and its obstacles [4, 3], as kind, start and end along x. The level scales
    the heights and the hill's angle; 0 is level ground without boxes. With `repeat` the pattern
    goes on sideways with a period of 2 * half_width."""
    rng, scale, boxes, obstacles = np.random.default_rng(seed), level / TOP, [], []
    wide = 50.0 if repeat else half_width

    def add(x0, x1, y0, y1, top):
        x0, x1, y0, y1, top = np.broadcast_arrays(x0, x1, y0, y1, top)
        boxes.append(np.stack([(x0 + x1) / 2, (y0 + y1) / 2, top / 2, (x1 - x0) / 2, (y1 - y0) / 2,
                               top / 2, np.zeros(top.shape)], -1).reshape(-1, 7))

    x = 0.0
    for kind in rng.permutation(4):
        x += GAP
        end = x + LENGTH[kind]
        if KINDS[kind] == "rough":
            i, j = np.mgrid[:round(LENGTH[kind] / TILE), :round(2 * half_width / TILE)] * TILE
            add(x + i, x + i + TILE, j - half_width, j - half_width + TILE,
                scale * rng.uniform(0.01, 0.16, i.shape))
        elif KINDS[kind] == "hill":
            angle = np.radians(20 * scale)
            rise, thick = 2 * np.tan(angle), 0.05    # m; half the thickness of a slope
            add(x + 2, x + 3, -wide, wide, rise)
            for middle, pitch in ((x + 1, -angle), (x + 4, angle)):
                boxes.append(np.array([[middle - thick * np.sin(pitch), 0, rise / 2 - thick * np.cos(pitch),
                                        1 / np.cos(pitch), wide, thick, pitch]]))
        elif KINDS[kind] == "blocks":
            y0, y1 = -half_width, half_width - (0 if repeat else 0.5)
            n = round(25 * (y1 - y0))
            x0, y0 = rng.uniform(x, x + 3, n), rng.uniform(y0, y1, n)
            add(x0, x0 + rng.uniform(0.25, 0.6, n), y0, y0 + rng.uniform(0.25, 0.5, n),
                scale * rng.uniform(0.05, 0.20, n))
        else:
            step = np.arange(6)
            add(x + 0.3 * step, end - 0.3 * step, -wide, wide, scale * 0.15 * (step + 1))
        obstacles.append([kind, x, end])
        x = end
    return np.concatenate(boxes) if level else np.zeros((0, 7)), np.array(obstacles)


def height_map(boxes, half_width):
    """Height of a repeating course's ground at the centres of its cells [x, y]; x starts at 0, y
    at -half_width."""
    rows = round(2 * half_width / CELL)
    heights = np.zeros((round((sum(LENGTH) + 5 * GAP) / CELL), rows))
    for x, y, z, length, width, thick, pitch in boxes:
        x, z = x + thick * np.sin(pitch), z + thick * np.cos(pitch)    # the top face's centre
        length *= np.cos(pitch)
        i = np.arange(np.ceil((x - length) / CELL - 0.5), np.floor((x + length) / CELL - 0.5) + 1, dtype=int)
        j = np.arange(np.ceil((y - width + half_width) / CELL - 0.5),
                      np.floor((y + width + half_width) / CELL - 0.5) + 1, dtype=int)[:rows] % rows
        cells = np.ix_(i, j)
        top = z - np.tan(pitch) * ((i + 0.5) * CELL - x)
        heights[cells] = np.maximum(heights[cells], top[:, None])
    return heights


def add_to_scene(boxes, scene):
    """The text of a MuJoCo scene with the boxes on its floor."""
    geoms = "".join(
        f'<geom type="box" pos="{x:.5f} {y:.5f} {z:.5f}" size="{a:.5f} {b:.5f} {c:.5f}" '
        f'quat="{np.cos(p / 2):.7f} 0 {np.sin(p / 2):.7f} 0" friction="1.0 0.005 0.0001" '
        'rgba="0.55 0.47 0.36 1" />\n' for x, y, z, a, b, c, p in boxes)
    return scene.replace("</worldbody>", geoms + "</worldbody>", 1)
