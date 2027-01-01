# Copyright (C) 2026 Ömer Tarık Banuş
"""The GPU robots against the same robots on the CPU.

  python3 -m pytest --confcutdir=src/rl_env/gpu src/rl_env/gpu/test_gpu.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[k] / part)
                for k, part in ((1, ""), (2, "training/gpu"))]
from gpu.env import GpuEnv, cfg, robot_model, wp

ROBOTS = 32


def make(device):
    env = GpuEnv(ROBOTS, device, seed=3, env_name="QuadrupedWBC-v3", obs_blocks="est_leg",
                 sim_config=cfg.CONFIG / "envpool_train_course.toml", override={"push_mode": 0})
    env.reset()
    return env, torch.zeros((ROBOTS, env.num_actions), device=env.device)


def walk(device):
    """1 s with the policy's action at zero and no kicks: the controller alone."""
    env, action = make(device)
    falls = sum(int(env.step(action)[2].sum()) for _ in range(100))
    assert falls == 0
    assert ((env.qpos[:, 2] > 0.28) & (env.qpos[:, 2] < 0.38)).all()
    assert env.qvel[:, 0].mean() > 0.2    # commands are 0.5 m/s on average


def test_contacts_are_those_of_the_full_model():
    scene = str(cfg.REPO / "src/controller/models/go2/scene.xml")
    models = mujoco.MjModel.from_xml_path(scene), robot_model(scene)
    random = np.random.default_rng(0)
    same = 0
    for _ in range(300):
        legs = random.uniform(-1, 1, 12) * np.tile([1.0, 1.5, 0.8], 4) + np.tile([0, 0.8, -1.6], 4)
        roll, pitch = random.uniform(-0.8, 0.8), random.uniform(-1.0, 1.0)
        touching, depths = [], []
        for model in models:
            data = mujoco.MjData(model)
            trunk = model.body("go2/base_link_inertia").id
            data.qpos[7:] = legs
            data.qpos[2] = 2.0    # in the air: which parts touch each other
            mujoco.mj_forward(model, data)
            touching.append({tuple(sorted(model.geom_bodyid[c.geom])) for c in data.contact})
            data.qpos[2] = 0.05   # on the floor: how deep the trunk is in it
            mujoco.mju_euler2Quat(data.qpos[3:7], [roll, pitch, 0], "xyz")
            mujoco.mj_forward(model, data)
            depths.append(min(c.dist for c in data.contact
                              if set(model.geom_bodyid[c.geom]) == {0, trunk}))
        same += touching[0] == touching[1]
        assert abs(depths[0] - depths[1]) < 1.5e-3
    assert same >= 0.98 * 300     # the shapes differ by up to a millimetre


def forces(device):
    """What the policy sees of the forces while the robot walks and something
    pushes its trunk to the left with 40 N."""
    env = GpuEnv(ROBOTS, device, seed=3, env_name="QuadrupedWBC-v3", obs_blocks=",".join(cfg.BLOCKS),
                 contact_flags="estimate", override={"push_mode": 0})
    env.reset()
    trunk = 1
    wp.to_torch(env.data.xfrc_applied)[:, trunk, 1] = 40.0
    action = torch.zeros((ROBOTS, env.num_actions), device=env.device)
    seen = [env.step(action)[0].clone() for _ in range(120)][60:]
    seen = torch.stack(seen).flatten(0, 1).cpu()
    est_foot, est_body, true_foot, est_leg = (
        seen[:, start:start + size] for start, size in ((54, 12), (66, 3), (81, 12), (93, 12)))
    assert abs(est_body[:, 1].mean() - 40) < 5
    weight = true_foot[:, 2::3].sum(1).mean()
    assert abs(weight - 147) < 15
    for estimate in (est_foot, est_leg):
        assert abs(estimate[:, 2::3].sum(1).mean() / weight - 1) < 0.15
    assert ((seen[:, 34:38] > 0.5) == (true_foot[:, 2::3] > 1)).float().mean() > 0.9
    assert env.check() == 0


def flight(device):
    """Kicked up at 3 m/s, the robot must come down on stretched legs."""
    env, action = make(device)
    for _ in range(60):
        env.step(action)
    env.qvel[:, 2] += 3.0
    for _ in range(46):    # 0.1 s before the landing
        env.step(action)
    model = robot_model(cfg.REPO / "src/controller/models/go2/scene.xml")
    feet = [model.geom(f"go2/foot_{k}").id for k in range(1, 5)]
    foot_height = wp.to_torch(env.data.geom_xpos)[:, feet, 2].mean(1)
    assert env.qpos[:, 2].median() > 0.6
    assert (env.qpos[:, 2] - foot_height).median() > 0.25    # 0.32 m while standing


def test_walks_on_the_cpu():
    walk("cpu")


def test_lands_on_stretched_legs_on_the_cpu():
    flight("cpu")


def test_senses_forces_on_the_cpu():
    forces("cpu")


def test_estimates_speed_and_height_from_the_legs():
    """With the filter of the course's config the policy sees the robot's own speed and height."""
    from score import to_world
    env = GpuEnv(ROBOTS, "cpu", seed=3, sim_config=cfg.CONFIG / "envpool_train_course.toml",
                 override={"push_mode": 0})
    env.reset()
    action, errors = torch.zeros((ROBOTS, env.num_actions)), []
    for step in range(200):
        obs = env.step(action)[0]
        to_body = env.qpos[:, 3:7] * torch.tensor([1, -1, -1, -1])
        errors.append(torch.stack([obs[:, 1] - to_world(to_body, env.qvel[:, :3])[:, 0],
                                   obs[:, 52] - env.qpos[:, 2]]))
    errors = torch.stack(errors[50:])
    assert (errors.mean((0, 2)).abs() < torch.tensor([0.05, 0.01])).all(), errors.mean((0, 2))
    assert (errors.std((0, 2)) < torch.tensor([0.10, 0.02])).all(), errors.std((0, 2))

    env.qvel[0, 0] = torch.nan    # breaks the robot, which must start again with a clean filter
    assert env.step(action)[2][0]
    assert all(env.step(action)[0].isfinite().all() for _ in range(5)) and env.broken == 1


def test_a_leg_that_lifts_first_goes_straight_up():
    """Swing curves on the GPU's robots: the front left foot, told to step high and to lift first,
    is higher than the others, and moves ahead later in its swing."""
    env = GpuEnv(ROBOTS, "cpu", seed=3, swing_curve_action=True,
                 override={"push_mode": 0, "command_min": [0.6, 0, 0], "command_max": [0.6, 0, 0]})
    env.reset()
    action, path = torch.zeros((ROBOTS, 33)), []
    action[:, 26] = action[:, 30] = 0.8
    for _ in range(150):
        obs = env.step(action)[0]
        path.append(obs[:, 38:50].view(-1, 4, 3) + obs[:, 52, None, None] * torch.tensor([0, 0, 1]))
    path = torch.stack(path[70:])    # [step, robot, foot, xyz] over the ground, in the trunk's frame
    top, step = path[..., 2].max(0)
    front = path[..., 0].gather(0, step[None])[0] - path[..., 0].amin(0)    # how far ahead it is at its top
    reach = path[..., 0].amax(0) - path[..., 0].amin(0)
    assert (top[:, 1] > top[:, [0, 2, 3]].amax(1) + 0.03).float().mean() > 0.9
    assert (front / reach)[:, 1].median() < (front / reach)[:, 0].median() - 0.1


def test_contact_flags_require_v2_or_v3():
    config = cfg.load_toml(cfg.CONFIG / "envpool_train_ramp123.toml")
    with pytest.raises(ValueError, match="contact_flags"):
        cfg.settings(config, env_name="QuadrupedWBC-v0", contact_flags="estimate")


def test_kick_score():
    from score import survival
    kicks = [("fwd", 0.1), ("down", 9.0)]
    result = survival(lambda obs: torch.zeros((len(obs), 25)), {}, kicks=kicks, robots=8,
                      seconds=0.5, device="cpu")
    assert result == {"fwd_0.1": 100, "down_9": 0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_walks_on_the_gpu():
    walk("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_lands_on_stretched_legs_on_the_gpu():
    flight("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_senses_forces_on_the_gpu():
    forces("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_gives_the_cpus_motor_commands():
    """Tick by tick from the same state; only rounding may differ."""
    (cpu, cpu_action), (gpu, gpu_action) = make("cpu"), make("cuda")
    torch.testing.assert_close(gpu.obs.cpu(), cpu.obs, atol=1e-4, rtol=1e-4)
    commands = []
    for tick in range(40):    # a full gait cycle
        commands.clear()
        for env, action in ((cpu, cpu_action), (gpu, gpu_action)):
            out = torch.zeros((ROBOTS, 60), device=env.device)

            def control():
                env.robots.call("control", action, env.num_actions, 0.0, env.qvel)
                env.robots.call("commands", out)
                env._run_physics()
            env._on_stream(control)
            commands.append(out.cpu())
        for name in ("qpos", "qvel", "qacc"):
            getattr(gpu, name).copy_(getattr(cpu, name))
        for env in (cpu, gpu):
            env._on_stream(lambda: env.robots.call("sense", env.qpos, env.qvel, env.qacc))
        # q_des, qd_des, tau_ff, kp and kd: 12 numbers each.
        for part, limit in zip(range(5), (1e-3, 2e-2, 5e-2, 1e-6, 1e-6)):
            a, b = (c[:, 12 * part:12 * part + 12] for c in commands)
            assert (a - b).abs().max() < limit, f"tick {tick}, part {part}"
