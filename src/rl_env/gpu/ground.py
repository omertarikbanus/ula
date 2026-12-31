# Copyright (C) 2026 Ömer Tarık Banuş
"""Bumpy ground for the GPU environment, with a level per robot.

One height field per level holds the bumps of --terrain-max-height, drawn as in
RoughTerrain.hh and kept for the whole run. Every robot is a world of its own, so all of
them share the fields: a robot starts at the world's origin as on flat ground, and the
field of its level is moved so that one of its level start squares, drawn anew for every
episode, lies there. Controller, reward and observation see no difference.
"""
import mujoco
import numpy as np
import torch
import warp as wp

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

    def fill(self, mj):
        """After compiling, which would stretch the heights to the whole range."""
        mj.hfield_data[:] = ((self.heights + BASE) / RANGE).ravel()

    def attach(self, mj, model, data):
        """Lets every robot have its own field and its own place on it."""
        n, self.terrain = data.nworld, mj.geom("terrain").id
        model.geom_dataid = wp.array(np.tile(mj.geom_dataid, (n, 1)), dtype=int)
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
        random_level = torch.randint(LEVELS, level.shape, device=level.device, dtype=level.dtype,
                                     generator=self.rng)
        self.level = torch.where(level < LEVELS, level, random_level)
        self.move(fell | timeout)

    def mean_height(self):
        return self.step * float(self.level.float().mean())
