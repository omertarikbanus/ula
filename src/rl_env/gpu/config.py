# Copyright (C) 2026 Ömer Tarık Banuş
"""Settings of the GPU environment, read from the TOML files of the CPU one."""
import math
import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "src/controller/config/robots/sim"
OBSERVATIONS = {"QuadrupedWBC-v0": 54, "QuadrupedWBC-v2": 93, "QuadrupedWBC-v3": 105}
# The bits of ObsBlock and the order of ContactFlags in wbc_observation.hh.
BLOCKS = {"est_foot": 1, "est_body": 2, "torque": 4, "true_foot": 8, "est_leg": 16}
CONTACT_FLAGS = ("schedule", "none", "truth", "estimate")
# What a policy's inputs and actions depend on besides env_name: in both trainers, and both environments.
POLICY_OPTIONS = ("obs_blocks", "contact_flags", "swing_height_action", "swing_curve_action", "swing_pause",
                  "bump_reflex", "history_frames")


def load_toml(path):
    """A config file with its %include lines; later keys win, as in rtcore."""
    path = Path(path)
    if str(path).startswith("/app/"):
        path = REPO / path.relative_to("/app")
    elif not path.is_absolute() and not path.exists():
        path = REPO / path
    merged, chunk = {}, []

    def merge(table):
        for name, values in table.items():
            if isinstance(values, dict):
                merged.setdefault(name, {}).update(values)
            else:
                merged[name] = values

    def flush():
        merge(tomllib.loads("\n".join(chunk)))
        chunk.clear()

    for line in path.read_text().splitlines():
        include = re.match(r"\s*%include\s+(\S+)", line)
        if include:
            flush()
            merge(load_toml(path.parent / include[1].strip("\"'")))
        else:
            chunk.append(line)
    flush()
    return merged


def observed_blocks(env_name, obs_blocks):
    """The bits of a comma list of BLOCKS, checked as the CPU environment does."""
    names = [name for name in obs_blocks.split(",") if name]
    unknown = set(names) - set(BLOCKS)
    if unknown:
        raise ValueError(f"unknown obs_blocks {sorted(unknown)}; expected {', '.join(BLOCKS)}")
    if names and env_name == "QuadrupedWBC-v0":
        raise ValueError("obs_blocks needs QuadrupedWBC-v2 or v3")
    if "est_leg" in names and env_name != "QuadrupedWBC-v3":
        raise ValueError("obs_blocks est_leg needs QuadrupedWBC-v3")
    return sum(BLOCKS[name] for name in set(names))


def settings(config, *, env_name="QuadrupedWBC-v0", obs_blocks="", contact_flags="schedule",
             swing_pause=0.0, bump_reflex=False, jitter_start=True, stagger=False, max_steps=1000):
    """Names and numbers for ula_batch_create, and the push ramp."""
    if contact_flags != "schedule" and env_name == "QuadrupedWBC-v0":
        raise ValueError("contact_flags needs QuadrupedWBC-v2 or v3")
    blocks, flags = observed_blocks(env_name, obs_blocks), CONTACT_FLAGS.index(contact_flags)
    sim, user = config["simulation"], config["user_parameters"]
    control, state = config["control_parameters"], config["state_estimator"]
    rl, plan = config["rl_command_source"], config.get("footstep_planner", {})
    if sim.get("sphere_foot", False):
        raise ValueError("sphere_foot is not supported on the GPU")
    if state["state_source"] not in ("estimator", "noisy_truth", "truth"):
        raise ValueError(f"unknown state_source {state['state_source']}")
    estimator = state["state_source"] == "estimator"
    noisy = state["state_source"] == "noisy_truth"
    sensors = sim.get("sensor_noise_enable", False)
    # What is computed only if something uses it.
    bump_reflex = bump_reflex or plan.get("bump_reflex", False)
    acts_on_forces = bump_reflex or contact_flags == "estimate"
    foot_body_force = state.get("foot_force_source", "per_leg") == "foot_body"
    foot_or_body = blocks & (BLOCKS["est_foot"] | BLOCKS["est_body"])
    low = [rl[f"policy_random_{a}_min"] for a in ("vx", "vy", "yaw")]
    high = [rl[f"policy_random_{a}_max"] for a in ("vx", "vy", "yaw")]
    if not rl["policy_random_velocity_enabled"]:
        raise ValueError("fixed commands are not supported on the GPU")

    s = {
        "dt": control["controller_dt"], "max_torque": control["max_torque"],
        "body_height": user["body_height"], "free_rise": 0.0, "contact_mu": user["contact_mu"],
        "base_weight": rl.get("floating_base_weight", user["floating_base_weight"]),
        "linear_limit": rl["policy_linear_limit"], "yaw_limit": rl["policy_yaw_limit"],
        "force_xy_limit": rl["force_xy_limit"], "force_z_max": rl["force_z_max"],
        "residual_xy_scale": rl["residual_xy_scale"],
        "height_limit": rl.get("height_residual_limit", 0.05),
        "phase_delta_min": rl["phase_delta_min"], "phase_delta_max": rl["phase_delta_max"],
        "range_cap": [max(abs(a), abs(b)) for a, b in zip(low, high)],
        "command_min": low, "command_max": high,
        "follow_ground": plan.get("follow_ground", False),
        "bump_reflex": bump_reflex, "swing_pause": swing_pause or plan.get("swing_pause", 0.0),
        "estimate_forces": bool(acts_on_forces or foot_or_body or blocks & BLOCKS["est_leg"]),
        "solve_foot_body": bool(foot_or_body or acts_on_forces and foot_body_force),
        "foot_body_force": foot_body_force,
        "force_observer_cutoff": state["force_observer_cutoff"],
        "noise_q": sensors * sim["sensor_joint_position_noise"],
        "noise_qd": sensors * sim["sensor_joint_velocity_noise"],
        "noise_position": noisy * state["truth_noise_position"],
        "noise_orientation": (sensors * sim["sensor_imu_orientation_noise"] if estimator
                              else noisy * state["truth_noise_orientation"]),
        "noise_velocity": noisy * state["truth_noise_velocity"],
        "noise_omega": (sensors * sim["sensor_imu_gyro_noise"] if estimator
                        else noisy * state["truth_noise_angular_velocity"]),
        "noise_acceleration": sensors * sim["sensor_imu_accel_noise"],
        "filter_base": estimator,
        # In the order of BaseFilterConfig.
        "filter": [control["controller_dt"], state["imu_process_noise_position"],
                   state["imu_process_noise_velocity"], state["foot_process_noise_position"],
                   state["foot_sensor_noise_position"], state["foot_sensor_noise_velocity"],
                   state["foot_height_sensor_noise"]],
        "start_position": sim["initial_position"],
        "start_leg": [math.radians(a) for a in sim["initial_leg_joint_deg"]],
        "start_height_noise": sim.get("initial_height_noise", 0.0),
        "jitter_start": jitter_start, "stagger": stagger, "max_steps": max_steps,
        "observations": OBSERVATIONS[env_name], "observed_blocks": blocks,
        # The thresholds are contact_est_on_n and contact_est_off_n of quadruped_wbc.h.
        "contact_flags": flags, "contact_on": 35.0, "contact_off": 20.0,
    }
    for name in ("ori", "body", "foot", "joint"):
        s[f"kp_{name}"], s[f"kd_{name}"] = user[f"Kp_{name}"], user[f"Kd_{name}"]

    s.update(push_mode=0, push_max=[0] * 3, push_ceiling=[0] * 6, push_none=0,
             push_on=0.2, push_period=1.0, push_first_cycle=3)
    ramp = None
    if sim.get("external_force_enable", False):
        if sim["external_force_type"] != "velocity" or sim["external_force_mode"] != "random" \
                or sim["external_force_frame"] != "world" \
                or sim.get("external_push_semantics", "add") != "add":
            raise ValueError("only random velocity kicks in the world frame are supported on the GPU")
        cardinal = sim.get("external_force_cardinal", False)
        s.update(push_mode=2 if cardinal else 1, push_max=sim["external_force_max"],
                 push_ceiling=sim.get("external_force_impulses", [0] * 6),
                 push_none=sim.get("external_force_noforce_probability", 0.0),
                 push_on=sim["external_force_on_duration"],
                 push_period=sim["external_force_on_duration"] + sim["external_force_off_duration"],
                 push_first_cycle=sim.get("external_force_onset_cycle", 3))
        if cardinal and sim.get("external_force_ramp_enable", False):
            ramp = (sim["external_force_ramp_fractions"], sim["external_force_ramp_ceilings"])
            s["push_ceiling"] = [1.0] * 6  # scaled by the ramp
    return s, ramp
