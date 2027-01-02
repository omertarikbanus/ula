# Copyright (C) 2026 Ömer Tarık Banuş
"""Uneven ground for the GPU environment, with a level per robot: bumps or obstacle courses.

One height field per level holds the bumps of --terrain-max-height, drawn as in
RoughTerrain.hh and kept for the whole run. Every robot is a world of its own, so all of
them share the fields: a robot starts at the world's origin as on flat ground, and the
field of its level is moved so that one of its level start squares, drawn anew for every
episode, lies there. Controller, reward and observation see no difference.

The obstacle courses (course.py) are boxes, because contacts with a height field are not
exact. A robot's world holds only the boxes nearest to it.
"""
import mujoco
import numpy as np
import torch
import warp as wp

from .course import MAP_CELL, draw, height_map

LEVELS = 9                       # as kTerrainLevels of quadruped_wbc.h
CELL = 0.1                       # m, as scene_rough.xml
BEHIND, AHEAD, SIDE = 5, 20, 6   # m of ground around a start square, as there
STARTS, APART = 32, 3            # start squares per level, and their distance along y (m)
BASE, RANGE = 0.1, 0.2           # the field reaches from -BASE to RANGE - BASE (m)


def bumps(max_height, seed):
    """Heights (m) [level, row, column] and the start squares' centres [start, x y], from the
    field's centre. Uniform in 1 cm steps between -h/2 and h/2, the squares level."""
    if not 0 < max_height / 2 <= min(BASE, RANGE - BASE):
        raise ValueError(f"terrain_max_height {max_height} does not fit the height field")
    random = np.random.default_rng(seed)
    x = np.arange(round((BEHIND + AHEAD) / CELL) + 1) * CELL - BEHIND
    y = np.arange(round((2 * SIDE + (STARTS - 1) * APART) / CELL) + 1) * CELL
    starts = SIDE + APART * np.arange(STARTS)
    level_square = ((np.abs(y[:, None] - starts).min(1) < 0.5 + 1e-6)[:, None]
                    & (np.abs(x) < 0.5 + 1e-6))
    heights = np.zeros((LEVELS, len(y), len(x)))
    for level in range(1, LEVELS):
        height = max_height * level / (LEVELS - 1)
        steps = max(1, round(height / 0.01))
        heights[level] = height * (random.integers(0, steps + 1, level_square.shape) / steps - 0.5)
        heights[level][level_square] = 0
    centre = np.array([x.mean(), y.mean()])
    return heights, np.stack([np.zeros(STARTS), starts], 1) - centre


class Ground:
    levels, again = LEVELS, 0    # past the top level a random one from `again` up follows

    def __init__(self, max_height, num_envs, seed, device):
        self.heights, starts = bumps(max_height, seed)
        self.step = max_height / (LEVELS - 1)    # m of bump height per level
        self.starts = torch.tensor(starts, dtype=torch.float32, device=device)
        self.rng = torch.Generator(device).manual_seed(seed)
        # Not from level 0 as on the CPU: 4,096 robots would need 33 M steps to the top.
        self.level = torch.randint(LEVELS, (num_envs,), device=device, generator=self.rng)

    def add_to(self, spec):
        """Bumps on top of the scene's floor, which moves down so that it fills no dip."""
        _, rows, columns = self.heights.shape
        for level in range(LEVELS):
            spec.add_hfield(name=f"level_{level}", nrow=rows, ncol=columns,
                            userdata=np.zeros(rows * columns), size=[
                                (columns - 1) * CELL / 2, (rows - 1) * CELL / 2, RANGE, 0.1])
        floor = spec.geom("floor")
        floor.pos = [0, 0, -BASE - 0.1]
        spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                                hfieldname="level_0", pos=[0, 0, -BASE], friction=floor.friction)

    def attach(self, mj, model, data):
        """Lets every robot have its own field and its own place on it."""
        n, self.terrain = data.nworld, mj.geom("terrain").id
        model.geom_dataid = wp.array(np.tile(mj.geom_dataid, (n, 1)), dtype=int)
        # Not before compiling, which would stretch the heights to the whole range.
        model.hfield_data = wp.array(((self.heights + BASE) / RANGE).ravel(), dtype=float)
        # Warp never writes the position of a geom that belongs to the world.
        self.field, self.place = wp.to_torch(model.geom_dataid), wp.to_torch(data.geom_xpos)
        model.opt.warn_overflow = False    # it would print for every such trunk; see env.check()
        self.move(torch.ones(n, dtype=torch.bool, device=self.level.device))

    def move(self, robots):
        """Puts a random start square of its level under each of these robots."""
        start = self.starts[torch.randint(STARTS, robots.shape, device=robots.device, generator=self.rng)]
        self.field[:, self.terrain] = torch.where(
            robots, self.level.to(self.field.dtype), self.field[:, self.terrain])
        self.place[:, self.terrain, :2] = torch.where(
            robots[:, None], -start, self.place[:, self.terrain, :2])

    def next_episode(self, fell, timeout, kept_up):
        """legged_gym's terrain curriculum, as UpdateTerrainLevel_ of quadruped_wbc.h: a fall
        costs a level, an episode with at least half the commanded distance lifts one, and past
        the top a random level follows."""
        level = (self.level - fell.long() + (timeout & kept_up).long()).clamp(min=0)
        random_level = torch.randint(self.again, self.levels, level.shape, device=level.device,
                                     dtype=level.dtype, generator=self.rng)
        self.level = torch.where(level < self.levels, level, random_level)
        self.move(fell | timeout)

    def follow(self, qpos):
        """Nothing to do: a field is large enough for an episode."""

    def mean_height(self):
        return self.step * float(self.level.float().mean())


NEAR = 40                        # boxes in a robot's world: on tiles all within 0.45 m of the trunk
VARIANTS, PERIOD = 64, 3.2       # courses per level, and the period they repeat with sideways (m)


class Course(Ground):
    """Obstacle courses along +x, in which the robots start at x = 0. Every tenth robot stays on
    level ground. In an exam robot i walks the same course every time, the next of the exam's seeds.

    Level 8 is the exam's. Two harder ones follow, and who has passed them goes on in the
    harder half: otherwise the exam's level is the edge of what the robots know, and a good
    policy spends most of its time on easy ground. Every other course has the blocks twice, as
    its first and third obstacle: they are what the robots fail on."""

    levels, again = 11, 5
    blocks_twice = (2, 0, 2, 1), (2, 1, 2, 3), (2, 3, 2, 0)    # see KINDS

    def __init__(self, num_envs, seed, device, exam=(), seen=False):
        """`exam`: seeds of the courses instead of those for training. `seen`: the robots are going
        to ask for height_at()."""
        self.exam, self.step = exam, 1    # levels are their own unit here
        self.half = 3.2 if exam else PERIOD / 2    # m, sideways, of the height maps
        drawn = ([draw(k) for k in exam] if exam else
                 [draw([seed, level, k], level, PERIOD / 2, True, self.blocks_twice[k % 3] if k % 2 else None)
                  for level in range(self.levels) for k in range(VARIANTS)])
        boxes = np.tile([-1000.0, 0, -10, 0.1, 0.1, 0.1, 0],    # where a course has fewer: far away
                        (len(drawn), max(len(b) for b, _ in drawn), 1))
        for to, (b, _) in zip(boxes, drawn):
            to[:len(b)] = b
        self.boxes = torch.tensor(boxes, dtype=torch.float32, device=device)
        self.heights = torch.tensor(np.stack([height_map(b, self.half) for b, _ in drawn]),
                                    dtype=torch.float32, device=device) if seen else None
        self.rng = torch.Generator(device).manual_seed(seed)
        self.level = torch.randint(self.levels, (num_envs,), device=device, generator=self.rng)
        self.flat = torch.arange(num_envs, device=device) % 10 == 0
        self.course = torch.arange(num_envs, device=device) % len(drawn)
        self.shift = torch.zeros(num_envs, device=device)    # of the pattern, sideways (m)

    def add_to(self, spec):
        for i in range(NEAR):
            spec.worldbody.add_geom(name=f"box_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1] * 3,
                                    friction=spec.geom("floor").friction)

    def attach(self, mj, model, data):
        """Lets every robot have its own boxes."""
        n, first = data.nworld, mj.geom("box_0").id
        model.opt.warn_overflow = False    # see env.check()
        model.geom_size = wp.array(np.tile(mj.geom_size, (n, 1, 1)), dtype=wp.vec3)
        model.geom_rbound = wp.array(np.tile(mj.geom_rbound, (n, 1)), dtype=float)
        model.geom_aabb = wp.array(np.tile(mj.geom_aabb.reshape(-1, 2, 3), (n, 1, 1, 1)), dtype=wp.vec3)
        # Warp never writes the pose of a geom that belongs to the world.
        self.size, self.bound, self.extent, self.place, self.turn = (
            wp.to_torch(a)[:, first:first + NEAR] for a in (
                model.geom_size, model.geom_rbound, model.geom_aabb, data.geom_xpos, data.geom_xmat))
        self.move(torch.ones(n, dtype=torch.bool, device=self.level.device))

    def move(self, robots):
        """Draws one of the courses of their level, and a place on it sideways, for these robots."""
        if self.exam:
            return
        self.level = self.level * ~self.flat
        drawn = self.level * VARIANTS + torch.randint(VARIANTS, robots.shape, device=robots.device,
                                                      generator=self.rng)
        shift = PERIOD * torch.rand(robots.shape, device=robots.device, generator=self.rng)
        self.course = torch.where(robots, drawn, self.course)
        self.shift = torch.where(robots, shift, self.shift)

    def follow(self, qpos):
        """Puts the boxes nearest to each trunk into its robot's world."""
        boxes, x, y = self.boxes[self.course], qpos[:, :1], qpos[:, 1:2]
        side = boxes[..., 1] + self.shift[:, None] - y
        if not self.exam:    # the copy of the pattern next to the robot
            side = (side + PERIOD / 2).remainder(PERIOD) - PERIOD / 2
        ahead = ((boxes[..., 0] - x).abs() - boxes[..., 3]).clamp(min=0)
        aside = (side.abs() - boxes[..., 4]).clamp(min=0)
        near = torch.hypot(ahead, aside).topk(NEAR, largest=False, sorted=False).indices
        boxes = boxes.gather(1, near[..., None].expand(-1, -1, boxes.shape[2]))
        self.place[..., 0], self.place[..., 2] = boxes[..., 0], boxes[..., 2]
        self.place[..., 1] = y + side.gather(1, near)
        self.size[:] = self.extent[:, :, 1] = boxes[..., 3:6]
        self.bound[:] = boxes[..., 3:6].norm(dim=-1)
        sin, cos = boxes[..., 6].sin(), boxes[..., 6].cos()
        self.turn[..., 0, 0] = self.turn[..., 2, 2] = cos
        self.turn[..., 0, 2], self.turn[..., 2, 0] = sin, -sin

    def height_at(self, x, y):
        """Height of the ground under points [n, k] of the robots' worlds."""
        _, rows, columns = self.heights.shape
        i = (x / MAP_CELL).long().clamp(0, rows - 1)
        j = ((y - self.shift[:, None] + self.half).remainder(2 * self.half) / MAP_CELL).long().clamp(0, columns - 1)
        return self.heights[self.course[:, None], i, j]

    def mean_height(self):
        """Mean level of the robots on obstacles."""
        return float(self.level.float().sum() / (~self.flat).sum())
