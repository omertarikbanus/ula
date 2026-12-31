# Copyright (C) 2026 Ömer Tarık Banuş
"""Thousands of robots with the policy's controller, in MuJoCo Warp.

The same task as QuadrupedWBC of ula_envs, on flat ground. Everything stays on
one device; on the CPU it runs too, slowly, for tests.
"""
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from . import config as cfg
from .batch import RobotBatch

LIBRARY = cfg.REPO / "data/gpu"
OBSERVATIONS = {"v0": 54, "v2": 93, "v3": 105}
POLICY_TICKS = 5


def simple_model(scene):
    """The scene with capsules in place of the legs' meshes. The robot touches only
    the floor. Masses and inertias are those of the file. The trunk keeps its mesh:
    its lowest point decides when the robot has fallen."""
    spec = mujoco.MjSpec.from_file(str(scene))
    capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
    for body in spec.bodies:
        if body.name == "go2/base_link_inertia":
            continue
        for geom in list(body.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                spec.delete(geom)
        if body.name.startswith("go2/hip_"):
            body.add_geom(type=capsule, fromto=[0, 0, 0, 0, 0, -0.213], size=[0.025, 0, 0])
        elif body.name.startswith("go2/knee_"):
            body.add_geom(type=capsule, fromto=[0, 0, 0, 0, 0, -0.213], size=[0.012, 0, 0])
    for mesh in list(spec.meshes):
        if mesh.name != "base":
            spec.delete(mesh)
    for body in spec.bodies[1:]:
        for geom in body.geoms:
            geom.contype, geom.conaffinity = 1, 0
    for geom in spec.worldbody.geoms:
        geom.contype, geom.conaffinity = 1, 1
    return spec.compile()


@wp.kernel(enable_backward=False)
def _clear(force: wp.array2d(dtype=float)):
    w, i = wp.tid()
    force[w, i] = 0.0


@wp.kernel(enable_backward=False)
def _normal_forces(nacon: wp.array(dtype=int), world: wp.array(dtype=int),
                   geom: wp.array(dtype=wp.vec2i), address: wp.array2d(dtype=int),
                   slot: wp.array(dtype=int), efc_force: wp.array2d(dtype=float),
                   njmax: int, force: wp.array2d(dtype=float)):
    """Adds each contact's normal force to its robot's slot (4 legs, trunk)."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    a, b = slot[geom[c][0]], slot[geom[c][1]]
    total = float(0.0)
    for k in range(address.shape[1]):  # pyramid edges add up to the normal force
        row = address[c, k]
        if row >= 0 and row < njmax:
            total += efc_force[world[c], row]
    if a >= 0:
        wp.atomic_add(force, world[c], a, total)
    if b >= 0:
        wp.atomic_add(force, world[c], b, total)


class GpuEnv:
    num_actions = 25

    def __init__(self, num_envs, device="cuda", *, seed=0, observations="v0", est_leg=False,
                 sim_config=cfg.CONFIG / "envpool_train_ramp123.toml", total_steps=85_000_000,
                 max_steps=1000, jitter_start=True, override=None, library=None, graph=True,
                 nconmax=24, njmax=96, solver_iterations=None):
        self.num_envs = n = num_envs
        self.num_obs = OBSERVATIONS[observations]
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0)
        settings, self.ramp = cfg.settings(
            cfg.load_toml(sim_config), observations=self.num_obs, est_leg=est_leg,
            jitter_start=jitter_start, max_steps=max_steps)
        settings.update(override or {})
        library = library or LIBRARY / ("libula_batch.so" if self.device.type == "cuda"
                                        else "libula_batch_cpu.so")
        models = cfg.REPO / "src/controller/models/go2"
        self.robots = RobotBatch(library, models / "go2.urdf", n, self.device, seed, settings)
        self.total_steps, self.steps_done = total_steps, 0

        wp.init()
        self.wp_device = wp.get_device(str(self.device))
        mj = simple_model(models / "scene.xml")
        if solver_iterations:
            mj.opt.iterations = solver_iterations
        self.substeps = round(settings["dt"] / mj.opt.timestep)
        slot = torch.full((mj.ngeom,), -1, dtype=torch.int32)
        for g in range(mj.ngeom):
            body = mj.body(mj.geom_bodyid[g]).name
            if body.startswith("go2/knee_"):
                slot[g] = int(body[-1]) - 1
            elif body == "go2/base_link_inertia":
                slot[g] = 4
        with wp.ScopedDevice(self.wp_device):
            self.model = mjw.put_model(mj)
            self.data = d = mjw.make_data(mj, nworld=n, nconmax=nconmax, njmax=njmax)
            self.force = wp.zeros((n, 5), dtype=float)  # legs FR FL HR HL, trunk
            self.slot = wp.array(slot.numpy(), dtype=int)
        self.qpos, self.qvel = wp.to_torch(d.qpos), wp.to_torch(d.qvel)
        self.ctrl, self.warmstart = wp.to_torch(d.ctrl), wp.to_torch(d.qacc_warmstart)
        self.contact_force = wp.to_torch(self.force)
        self.trunk_force = torch.zeros(n, device=self.device)
        self.obs = torch.zeros((n, self.num_obs), device=self.device)
        self.final_obs = torch.zeros_like(self.obs)
        self.reward = torch.zeros(n, device=self.device)
        self.fell = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.timeout = torch.zeros(n, dtype=torch.bool, device=self.device)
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
        wp.launch(_normal_forces, dim=d.contact.worldid.shape[0], inputs=[
            d.nacon, d.contact.worldid, d.contact.geom, d.contact.efc_address, self.slot,
            d.efc.force, d.njmax, self.force])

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
        """Largest kick of the training ramp now (m/s); 1 without a ramp."""
        if self.ramp is None:
            return 1.0
        fractions, ceilings = self.ramp
        return ceilings[sum(self.steps_done >= f * self.total_steps for f in fractions)]

    def _on_stream(self, work):
        if self.stream is None:
            with self._scope():
                return work()
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream), self._scope():
            result = work()
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        return result

    @torch.no_grad()
    def reset(self):
        self._on_stream(lambda: self.robots.call(
            "start", None, self.qpos, self.qvel, self.warmstart, self.obs))
        return self.obs

    @torch.no_grad()
    def step(self, actions):
        """(obs, reward, fell, timeout, final_obs, info). obs is that of the new
        episode where one ended, final_obs the last of the old one. The tensors
        are written again by the next step."""
        actions = torch.nan_to_num(actions.detach()).to(torch.float32).contiguous()

        def run():
            count, scale = actions.shape[1], self.push_ceiling()
            for _ in range(POLICY_TICKS):
                self._timed("controller", lambda: self.robots.call(
                    "control", actions, count, scale, self.qvel))
                self._timed("physics", self._run_physics)
                self._timed("sensors", lambda: self.robots.call("sense", self.qpos, self.qvel))
            self._timed("finish", lambda: finish(count))

        def finish(count):
            self._forces()
            self.trunk_force.copy_(self.contact_force[:, 4])
            self.robots.call("finish", actions, count, self.trunk_force, self.final_obs,
                             self.reward, self.fell, self.timeout)
            self.obs.copy_(self.final_obs)
            self.robots.call("start", self.fell | self.timeout, self.qpos, self.qvel,
                             self.warmstart, self.obs)

        self._on_stream(run)
        self.steps_done += self.num_envs
        return (self.obs, self.reward, self.fell, self.timeout, self.final_obs,
                {"push_ceiling": self.push_ceiling()})

    def close(self):
        self.graph = None
        self.robots.close()
