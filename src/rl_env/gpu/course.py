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
TOP = 8                          # the exam's level; training has two harder ones
TILE, MAP_CELL = 0.16, 0.05      # m, of the rough tiles and of height_map()


def draw(seed, level=TOP, half_width=3.04, repeat=False, kinds=None):
    """A course with the four obstacles in random order, or with `kinds`: its boxes [n, 7], as
    centre x y z, half sizes x y z and pitch, and its obstacles [4, 3], as kind, start and end
    along x. The level scales the heights and the hill's angle; 0 is level ground without boxes.
    With `repeat` the pattern goes on sideways with a period of 2 * half_width."""
    rng, scale, boxes, obstacles = np.random.default_rng(seed), level / TOP, [], []
    wide = half_width * (2 if repeat else 1)    # more, and Warp loses contacts with the shins

    def add(x0, x1, y0, y1, top):
        x0, x1, y0, y1, top = np.broadcast_arrays(x0, x1, y0, y1, top)
        boxes.append(np.stack([(x0 + x1) / 2, (y0 + y1) / 2, top / 2, (x1 - x0) / 2, (y1 - y0) / 2,
                               top / 2, np.zeros(top.shape)], -1).reshape(-1, 7))

    x = 0.0
    for kind in rng.permutation(4) if kinds is None else kinds:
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
    rows = round(2 * half_width / MAP_CELL)
    heights = np.zeros((round((sum(LENGTH) + 5 * GAP) / MAP_CELL), rows))
    for x, y, z, length, width, thick, pitch in boxes:
        x, z = x + thick * np.sin(pitch), z + thick * np.cos(pitch)    # the top face's centre
        length *= np.cos(pitch)
        i = np.arange(np.ceil((x - length) / MAP_CELL - 0.5), np.floor((x + length) / MAP_CELL - 0.5) + 1, dtype=int)
        j = np.arange(np.ceil((y - width + half_width) / MAP_CELL - 0.5),
                      np.floor((y + width + half_width) / MAP_CELL - 0.5) + 1, dtype=int)[:rows] % rows
        cells = np.ix_(i, j)
        top = z - np.tan(pitch) * ((i + 0.5) * MAP_CELL - x)
        heights[cells] = np.maximum(heights[cells], top[:, None])
    return heights


def add_to_scene(boxes, scene):
    """The text of a MuJoCo scene with the boxes on its floor."""
    geoms = "".join(
        f'<geom type="box" pos="{x:.5f} {y:.5f} {z:.5f}" size="{a:.5f} {b:.5f} {c:.5f}" '
        f'quat="{np.cos(p / 2):.7f} 0 {np.sin(p / 2):.7f} 0" friction="1.0 0.005 0.0001" '
        'rgba="0.55 0.47 0.36 1" />\n' for x, y, z, a, b, c, p in boxes)
    return scene.replace("</worldbody>", geoms + "</worldbody>", 1)


EXAM = range(10_000, 10_128)    # the seeds of the exam's courses, all at level TOP
ROBOT_KG = 15.017               # as in docs/evaluation.md


def exam_suffix(seeds, speed):
    """What the results of other exams than the usual one add to their file's name."""
    return (f"_courses{seeds[0]}" if seeds != EXAM else "") + (f"_speed{speed:g}" if speed != 0.8 else "")


class Exam:
    """Follows robots that start at x = 0 on courses of level TOP, and says how far they got.
    Robot i walks draw(seeds[i])."""

    def __init__(self, seeds):
        self.seeds = np.asarray(seeds)
        drawn, of = np.unique(self.seeds, return_inverse=True)
        self.obstacles = np.stack([draw(int(seed))[1] for seed in drawn])[of]
        n = len(self.seeds)
        self.reach, self.steps, self.effort = np.zeros(n), np.zeros(n), np.zeros((n, 4))
        self.active, self.fell, self.left = np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool)

    @classmethod
    def join(cls, exams):
        """One exam with the robots of several."""
        whole = cls([EXAM[0]])
        for name in vars(whole):
            setattr(whole, name, np.concatenate([getattr(exam, name) for exam in exams]))
        return whole

    def step(self, x, y, fell, effort=np.zeros(4)):
        """After every policy step: true trunk positions, who fell in it, and the legs' effort in it
        [n, 4] (work J, integral of torque squared, peak torque N m, joint seconds at the limit).
        Returns whether anyone is still on the way."""
        _, start, end = np.moveaxis(self.obstacles, 2, 0)
        beside = ((x[:, None] > start) & (x[:, None] < end)).any(1) & (np.abs(y) > 2.9)
        self.left |= self.active & beside
        self.fell |= self.active & ~beside & fell
        self.active &= ~beside & ~fell
        self.reach = np.where(self.active, np.maximum(self.reach, x), self.reach)
        self.steps += self.active
        effort = effort * self.active[:, None]
        self.effort = np.where([0, 0, 1, 0], np.maximum(self.effort, effort), self.effort + effort)
        self.active &= self.reach < end[:, -1]
        return self.active.any()

    def results(self):
        """Percent of the robots by how they ended, [passed, tried] per obstacle and, over the robots
        that crossed, the effort as in docs/evaluation.md. Then per course, by seed: who crossed, and
        the mean time (s) and cost of transport of those."""
        crossed = self.reach >= self.obstacles[:, -1, 2]
        stuck = ~(crossed | self.fell | self.left)
        percent = {name: round(100 * float(who.mean()), 1) for name, who in (
            ("crossed", crossed), ("fell", self.fell), ("stuck", stuck), ("left", self.left))}
        obstacles = {}
        for kind, name in enumerate(KINDS):
            _, start, end = self.obstacles[self.obstacles[:, :, 0] == kind].T
            middle = (start + end) / 2
            parts = ([(f"{name} up", start - GAP, middle), (f"{name} down", middle, end)]
                     if name == "stairs" else [(name, start - GAP, end)])
            for part, x0, x1 in parts:
                passed = self.reach >= x1
                tried = (self.reach >= x0) & (passed | ~self.left)
                obstacles[part] = [int(passed.sum()), int(tried.sum())]
        drawn, of = np.unique(self.seeds, return_inverse=True)
        mean = lambda numbers: [round(float(numbers[crossed & (of == k)].mean()), 3) if c else None
                                for k, c in enumerate(crossings)]
        crossings = np.bincount(of[crossed], minlength=len(drawn)).tolist()
        out = dict(robots=len(crossed), **percent, obstacles=obstacles, seeds=[int(drawn[0]), int(drawn[-1])],
                   crossings=crossings, times=mean(0.01 * self.steps))
        if crossed.any() and self.effort.any():
            work, squares, peak, limited = self.effort[crossed].T
            joint_seconds = 12 * 0.01 * self.steps[crossed]
            transport = self.effort[:, 0] / (ROBOT_KG * 9.81 * np.maximum(self.reach, 1e-9))
            out.update(torque_rms=round(float(np.sqrt(squares.sum() / joint_seconds.sum())), 2),
                       torque_peak=round(float(peak.max()), 1),
                       at_torque_limit=round(100 * float(limited.sum() / joint_seconds.sum()), 2),
                       energy=round(float(work.mean()), 1),
                       cost_of_transport=round(float(transport[crossed].mean()), 3),
                       costs_of_transport=mean(transport))
        return out


def summary(results):
    """The results in two lines."""
    return ("crossed {crossed:.1f} % of {robots}, fell {fell:.1f}, stuck {stuck:.1f}, left {left:.1f} | passed: "
            .format(**results)
            + ", ".join(f"{name} {100 * p / max(t, 1):.0f} %" for name, (p, t) in results["obstacles"].items())
            + ("\n  torque rms {torque_rms} N m, peak {torque_peak}, at the limit {at_torque_limit} % of the time, "
               "energy {energy} J, cost of transport {cost_of_transport}".format(**results)
               if "energy" in results else ""))
