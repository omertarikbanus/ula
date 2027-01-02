# Copyright (C) 2026 Ömer Tarık Banuş
"""Thousands of robots with the policy's controller, in MuJoCo Warp.

The same task as QuadrupedWBC of ula_envs, on flat ground, bumps or obstacle courses (ground.py).
Everything stays on one device; on the CPU it runs too, slowly, for tests.
"""
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp
from mujoco_warp._src.types import OverflowType

from . import config as cfg
from .batch import RobotBatch
from .ground import Course, Ground

LIBRARY = cfg.REPO / "data/gpu"
POLICY_TICKS = 5
CRITIC_TRUTH = 60
# One past frame as in quadruped_wbc.h: velocities, roll, pitch, joints, contact flags, gait phase, the
# forces est_foot and est_body if one is observed, then the action that led to it.
FRAME_INPUTS, FRAME_FORCES, FRAME_STRIDE = [*range(1, 9), *range(10, 38), 50, 51], [*range(54, 69)], 4


def robot_model(scene, ground=None):
    """The scene, with every mesh and the robot's contacts with itself. Of the lower
    legs only the foot spheres touch the floor: the calf's mesh encloses the foot and
    would add up to four contacts to the sphere's one. Boxes touch the whole leg. The
    convex hulls get 128 corners instead of about 1,000, which moves their surface by
    1 mm at most."""
    FLOOR, ROBOT, BOX = 1, 2, 4
    spec = mujoco.MjSpec.from_file(str(scene))
    for mesh in spec.meshes:
        mesh.maxhullvert = 128
    for body in spec.bodies[1:]:
        for geom in body.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_SPHERE:
                geom.contype, geom.conaffinity = FLOOR | BOX, 0
            elif body.name.startswith("go2/knee_"):
                geom.contype, geom.conaffinity = ROBOT | BOX, ROBOT
            else:
                geom.contype, geom.conaffinity = FLOOR | ROBOT | BOX, ROBOT
    if ground:
        ground.add_to(spec)
    for geom in spec.worldbody.geoms:
        geom.contype = geom.conaffinity = BOX if geom.type == mujoco.mjtGeom.mjGEOM_BOX else FLOOR
    return spec.compile()


def to_world(quaternion, v):
    """Rotates v by quaternions (w, x, y, z)."""
    w, axis = quaternion[..., :1], quaternion[..., 1:]
    t = 2 * torch.linalg.cross(axis, v)
    return v + w * t + torch.linalg.cross(axis, t)


@wp.kernel(enable_backward=False)
def _clear(force: wp.array2d(dtype=float)):
    w, i = wp.tid()
    force[w, i] = 0.0


LOWER_LEGS, TRUNK, FLOOR, OTHER = range(4), 4, 5, 6    # parts for _contact_forces


@wp.kernel(enable_backward=False)
def _contact_forces(nacon: wp.array(dtype=int), world: wp.array(dtype=int),
                    geom: wp.array(dtype=wp.vec2i), frame: wp.array(dtype=wp.mat33),
                    friction: wp.array(dtype=Any), address: wp.array2d(dtype=int),
                    part: wp.array(dtype=int), efc_force: wp.array2d(dtype=float),
                    njmax: int, force: wp.array2d(dtype=float)):
    """World-frame forces, summed per robot: of the floor on each lower leg (12
    numbers), then of all contacts on the trunk (3)."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    a, b = int(part[geom[c][0]]), int(part[geom[c][1]])
    # The force is the one on the second geom; it points the other way on the first.
    slot, sign = int(-1), float(1.0)
    if a == FLOOR and b < TRUNK or a != TRUNK and b == TRUNK:
        slot = b
    if b == FLOOR and a < TRUNK or b != TRUNK and a == TRUNK:
        slot = a
        sign = -1.0
    if slot < 0:
        return
    edge = wp.vec4(0.0)    # of the friction pyramid; condim is 3 for every pair
    for k in range(4):
        row = address[c, k]
        if row >= 0 and row < njmax:
            edge[k] = efc_force[world[c], row]
    local = wp.vec3(edge[0] + edge[1] + edge[2] + edge[3],
                    (edge[0] - edge[1]) * friction[c][0], (edge[2] - edge[3]) * friction[c][1])
    f = wp.transpose(frame[c]) @ local
    for i in range(3):
        wp.atomic_add(force, world[c], 3 * slot + i, sign * f[i])


class GpuEnv:
    def __init__(self, num_envs, device="cuda", *, seed=0, env_name="QuadrupedWBC-v0",
                 obs_blocks="", contact_flags="schedule", terrain_max_height=0.0,
                 course=None, swing_height_action=False, swing_curve_action=False, bump_reflex=False,
                 privileged_critic=False, history_frames=0,
                 sim_config=cfg.CONFIG / "envpool_train_ramp123.toml", total_steps=85_000_000,
                 max_steps=1000, jitter_start=True, stagger=False, override=None, library=None,
                 graph=True,
                 nconmax=24, njmax=192, solver_iterations=None):
        self.num_envs = n = num_envs
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0)
        settings, self.ramp = cfg.settings(
            cfg.load_toml(sim_config), env_name=env_name, obs_blocks=obs_blocks,
            contact_flags=contact_flags, bump_reflex=bump_reflex, jitter_start=jitter_start,
            stagger=stagger, max_steps=max_steps)
        self.kicks = course == "train"    # those of _kick() instead of the config's
        settings.update({"push_mode": 0} if self.kicks else {})
        settings.update(override or {})
        self.num_actions = 33 if swing_curve_action else 26 if swing_height_action else 25
        # An observation is the policy's inputs, its history, then what only the critic sees.
        self.actor_obs, self.truth = settings["observations"], CRITIC_TRUTH * privileged_critic
        forces = settings["observed_blocks"] & (cfg.BLOCKS["est_foot"] | cfg.BLOCKS["est_body"])
        inputs = FRAME_INPUTS + FRAME_FORCES * bool(forces)
        self.history = history_frames, len(inputs) + self.num_actions
        self.num_obs = self.actor_obs + history_frames * self.history[1] + self.truth
        library = library or LIBRARY / ("libula_batch.so" if self.device.type == "cuda"
                                        else "libula_batch_cpu.so")
        models = cfg.REPO / "src/controller/models/go2"
        self.robots = RobotBatch(library, models / "go2.urdf", n, self.device, seed, settings)
        self.total_steps, self.steps_done = total_steps, 0

        wp.init()
        self.wp_device = wp.get_device(str(self.device))
        # Per-robot bumps up to terrain_max_height (m, peak to peak), or the obstacle courses
        # for training ("train") or the exam ("exam"); without either the flat floor.
        self.ground = (Course(n, seed, self.device, course == "exam", privileged_critic) if course else
                       Ground(terrain_max_height, n, seed, self.device) if terrain_max_height else None)
        mj = robot_model(models / "scene.xml", self.ground)
        if solver_iterations:
            mj.opt.iterations = solver_iterations
        self.substeps = round(settings["dt"] / mj.opt.timestep)
        part = [OTHER] * mj.ngeom
        for g in range(mj.ngeom):
            body = mj.body(mj.geom_bodyid[g]).name
            if body.startswith("go2/knee_"):
                part[g] = int(body[-1]) - 1    # FR FL HR HL
            elif body == "go2/base_link_inertia":
                part[g] = TRUNK
            elif body == "world":
                part[g] = FLOOR
        with wp.ScopedDevice(self.wp_device):
            self.model = mjw.put_model(mj)
            self.data = d = mjw.make_data(mj, nworld=n, nconmax=nconmax, njmax=njmax)
            self.force = wp.zeros((n, 15), dtype=float)
            self.part = wp.array(part, dtype=int)
            if self.ground:
                self.ground.attach(mj, self.model, d)
        self.qpos, self.qvel, self.qacc = (wp.to_torch(a) for a in (d.qpos, d.qvel, d.qacc))
        self.ctrl, self.warmstart = wp.to_torch(d.ctrl), wp.to_torch(d.qacc_warmstart)
        self.contact_force = wp.to_torch(self.force)
        # The policy's inputs, which the robots write, and the frames of the last steps, oldest first.
        self.seen, self.final_seen = torch.zeros((2, n, self.actor_obs), device=self.device)
        self.frame_inputs = torch.tensor(inputs, device=self.device)
        self.frames = torch.zeros((n, FRAME_STRIDE * max(history_frames - 1, 0) + 1, self.history[1]),
                                  device=self.device)
        # The points around the trunk at which the critic sees the ground (m).
        self.ahead = (0.1 * torch.arange(15, device=self.device) - 0.4).repeat_interleave(3)
        self.side = (0.17 * (torch.arange(3, device=self.device) - 1)).repeat(15)
        self.reward = torch.zeros(n, device=self.device)
        self.fell = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.timeout = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.kept_up = torch.zeros(n, dtype=torch.bool, device=self.device)
        # Of the last policy step: |power|, squared torque, peak torque, motors at the limit;
        # all but the peak are sums over the motors and the physics steps.
        self.effort = torch.zeros((n, 4), device=self.device)
        self.broken = torch.zeros((), dtype=torch.long, device=self.device)
        self.graph, self.use_graph = None, graph and self.device.type == "cuda"
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        # One object: Warp looks a running capture up by it, not by the CUDA stream.
        self.wp_stream = wp.stream_from_torch(self.stream) if self.stream else None
        self.timing = None  # set to {} to time the parts, which slows it down

    # Warp and the robot library both run on self.stream.
    def _scope(self):
        if self.stream is None:
            return wp.ScopedDevice(self.wp_device)
        return wp.ScopedStream(self.wp_stream)

    def _physics(self):
        for _ in range(self.substeps):
            self.robots.call("torque", self.qpos, self.qvel, self.ctrl)
            mjw.step(self.model, self.data)

    def _forces(self):
        d = self.data
        wp.launch(_clear, dim=self.force.shape, inputs=[self.force])
        wp.launch(_contact_forces, dim=d.contact.worldid.shape[0], inputs=[
            d.nacon, d.contact.worldid, d.contact.geom, d.contact.frame, d.contact.friction,
            d.contact.efc_address, self.part, d.efc.force, d.njmax, self.force])

    def _timed(self, name, work):
        if self.timing is None:
            return work()
        torch.cuda.synchronize() if self.stream else None
        start = time.perf_counter()
        work()
        torch.cuda.synchronize() if self.stream else None
        self.timing[name] = self.timing.get(name, 0.0) + time.perf_counter() - start

    def _run_physics(self):
        if not self.use_graph:
            return self._physics()
        if self.graph is None:
            self._physics()  # loads all kernels, then one more pass is recorded
            with wp.ScopedCapture(stream=self.wp_stream) as capture:
                self._physics()
            self.graph = capture.graph
            return
        wp.capture_launch(self.graph, stream=self.wp_stream)

    def push_ceiling(self):
        """Largest kick now (m/s), by the config's ramp; 1 without a ramp. On the training
        courses that of the robots on level ground: none in the first half of the run, then
        from 1 to 3."""
        if self.kicks:
            half = 2 * self.steps_done / self.total_steps - 1
            return 1 + 2 * min(half, 1) if half >= 0 else 0.0
        if self.ramp is None:
            return 1.0
        fractions, ceilings = self.ramp
        return ceilings[sum(self.steps_done >= f * self.total_steps for f in fractions)]

    def check(self):
        """Stops if contacts were lost: a list of the simulator was too short. Returns
        how many robots had a state that is not finite since the last call. They
        count as fallen."""
        # A trunk flat on bumps touches more than the 50 triangles Warp looks at, and one on
        # tiles needs more than njmax rows. It has fallen anyway, so these flags do not count.
        lists = ~int(OverflowType.NEFC if isinstance(self.ground, Course) else OverflowType.HFIELD)
        overflow = int((wp.to_torch(self.data.overflow) & lists).max())
        if overflow:
            raise RuntimeError(f"MuJoCo Warp lost contacts (overflow bits {overflow}): "
                               "raise nconmax or njmax")
        broken = int(self.broken)
        self.broken.zero_()
        return broken

    def _on_stream(self, work):
        if self.stream is None:
            with self._scope():
                return work()
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream), self._scope():
            result = work()
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        return result

    def _kick(self):
        """Random horizontal kicks on the training courses: one every 10 s and up to 1 m/s on the
        obstacles, every 3 s and up to the ceiling on level ground."""
        ceiling, flat = self.push_ceiling(), self.ground.flat
        draw = torch.rand((3, self.num_envs), device=self.device, generator=self.ground.rng)
        kicked = draw[0] < torch.where(flat, 0.01 / 3, 0.01 / 10)
        size = kicked * draw[1] * torch.where(flat, ceiling, min(ceiling, 1.0))
        angle = 2 * torch.pi * draw[2]
        self.qvel[:, :2] += torch.stack((size * angle.cos(), size * angle.sin()), 1)

    def _remember(self, seen, actions, started=None):
        """Adds the frame of a step to the history. For robots that start, all of it: as if they
        had always stood like this."""
        frame = torch.cat((seen[:, self.frame_inputs], actions), 1)[:, None]
        self.frames = (torch.cat((self.frames[:, 1:], frame), 1) if started is None else
                       torch.where(started[:, None, None], frame, self.frames))

    def _observation(self, seen, started):
        """The policy's inputs, its history and what only the critic sees."""
        history = self.frames[:, ::FRAME_STRIDE][:, :self.history[0]].flatten(1)
        return torch.cat((seen, history, *([self._truth(started)] if self.truth else [])), 1)

    def _truth(self, started):
        """What only the critic sees, as WritePrivileged of quadruped_wbc.h: the trunk's height
        over the ground at 15 x 3 points around it, its velocity, and the ground's force on each
        foot, both in its own frame. The robots in `started` have no contact forces yet."""
        axes = to_world(self.qpos[:, None, 3:7], torch.eye(3, device=self.device)[None])    # of the trunk, [n, axis, xyz]
        cos, sin = torch.nn.functional.normalize(axes[:, 0, :2]).split(1, 1)
        over = self.qpos[:, 2:3] - self.ground.height_at(
            self.qpos[:, :1] + cos * self.ahead - sin * self.side,
            self.qpos[:, 1:2] + sin * self.ahead + cos * self.side)
        vectors = torch.cat((self.qvel[:, :3], self.contact_force[:, :12] * ~started[:, None]), 1)
        vectors = (vectors.view(-1, 5, 3) @ axes.mT).flatten(1).clamp(-500, 500)
        return torch.cat((over.clamp(-1, 2), vectors), 1).nan_to_num()

    def mirror(self):
        """The left-right mirror image of observations and of actions, as (index, sign) each:
        image = x[:, index] * sign."""
        def part(first, signs, legs=(0,)):
            return [(first + len(signs) * leg + i, sign) for leg in legs for i, sign in enumerate(signs)]
        # x y z, or torque-like roll pitch yaw; abduction hip knee. The legs are FR FL RR RL.
        place, turn, joints, swap = (1, -1, 1), (-1, 1, -1), (-1, 1, 1), (1, 0, 3, 2)
        seen = (part(0, (1, *place, *turn, *turn)) + part(10, joints, swap) + part(22, joints, swap)
                + part(34, (1,), swap) + part(38, place, swap) + part(50, (1, 1, 1, 1))
                + part(54, place, swap) + part(66, place) + part(69, joints, swap)
                + part(81, place, swap) + part(93, place, swap))
        base = max(n for n in (54, 93, 105) if n <= self.actor_obs)    # of v0, v2 and v3, then the bump
        seen = seen[:base] + part(base, (1,) * (self.actor_obs - base))
        acts = part(0, (1, -1, -1)) + part(3, place, swap) + part(15, (1, -1), swap) + part(23, (1, 1))
        acts += part(25, (1,), swap) + part(29, (1,), swap) if self.num_actions == 33 else part(25, (1,))
        acts = acts[:self.num_actions]
        inputs, (frames, width) = self.frame_inputs.tolist(), self.history
        frame = [(inputs.index(seen[i][0]), seen[i][1]) for i in inputs]
        frame += [(len(inputs) + i, sign) for i, sign in acts]
        truth = [(3 * i + 2 - j, 1) for i in range(15) for j in range(3)] + part(45, place) + part(48, place, swap)
        parts = [seen] + [frame] * frames + [truth] * bool(self.truth)
        whole, first = [], 0
        for one in parts:
            whole += [(first + i, sign) for i, sign in one]
            first += len(one)
        return tuple((torch.tensor([i for i, _ in image], device=self.device),
                      torch.tensor([float(s) for _, s in image], device=self.device)) for image in (whole, acts))

    def _start(self, robots=None):
        """Starts an episode for these robots, or for all, and returns everyone's observation."""
        self.robots.call("start", robots, self.qpos, self.qvel, self.warmstart, self.seen)
        started = torch.ones_like(self.fell) if robots is None else robots
        self._remember(self.seen, torch.zeros((self.num_envs, self.num_actions), device=self.device), started)
        return self._observation(self.seen, started)

    @torch.no_grad()
    def reset(self):
        self.obs = self._on_stream(self._start)
        return self.obs

    @torch.no_grad()
    def step(self, actions):
        """(obs, reward, fell, timeout, final_obs, info). obs is that of the new
        episode where one ended, final_obs the last of the old one. The tensors
        are written again by the next step."""
        actions = torch.nan_to_num(actions.detach()).to(torch.float32).contiguous()

        def run():
            count, scale = actions.shape[1], self.push_ceiling()
            if self.ground:
                self._timed("ground", lambda: self.ground.follow(self.qpos))
            if self.kicks:
                self._kick()
            for _ in range(POLICY_TICKS):
                self._timed("controller", lambda: self.robots.call(
                    "control", actions, count, scale, self.qvel))
                self._timed("physics", self._run_physics)
                self._timed("sensors", lambda: self.robots.call(
                    "sense", self.qpos, self.qvel, self.qacc))
            self._timed("finish", lambda: finish(count))

        def finish(count):
            self._forces()
            self.robots.call("finish", actions, count, self.contact_force, self.final_seen,
                             self.reward, self.fell, self.timeout, self.kept_up, self.effort)
            self.seen.copy_(self.final_seen)
            self._remember(self.final_seen, actions)
            self.final_obs = self._observation(self.final_seen, torch.zeros_like(self.fell))
            finite = self.qpos.isfinite().all(1) & self.qvel.isfinite().all(1)
            self.broken += (~finite).sum()
            if self.ground:
                self.ground.next_episode(self.fell, self.timeout, self.kept_up)
            self.obs = self._start(self.fell | self.timeout)

        self._on_stream(run)
        self.steps_done += self.num_envs
        return (self.obs, self.reward, self.fell, self.timeout, self.final_obs,
                {"push_ceiling": self.push_ceiling()})

    def close(self):
        self.graph = None
        self.robots.close()
