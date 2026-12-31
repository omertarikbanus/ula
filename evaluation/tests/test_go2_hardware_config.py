"""Static configuration tests for the Go2 hardware mode (Stage 0).

No DDS, no robot: validates the config trees, the joint-sign table against
the pinned defaults, and the loopback/real-robot gating differences. Part of
the static gates in docs/go2.md.
"""

import os
import sys
import tomllib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO = os.path.join(ROOT, "src", "controller")
VERSIONS = os.path.join(REPO, "config", "versions", "go2")
ROBOT_REAL = os.path.join(REPO, "config", "robots", "unitree_go2")
ROBOT_LOOP = os.path.join(REPO, "config", "robots", "unitree_go2_loopback")

EXPECTED_SIGNS = [1, -1, -1, 1, -1, -1, 1, -1, -1, 1, -1, -1]
EXPECTED_OFFSETS = [0] * 12


def read_toml(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def variant_config(robot_dir):
    """Merged version + robot config, mirroring main.cc's include chain
    (later keys win). robotlist.toml itself only carries metadata and the
    %include directive (a project extension tomllib cannot parse), so the
    effective merge is versionlist + overrides."""
    cfg = {}
    for path in (os.path.join(VERSIONS, "versionlist.toml"),
                 os.path.join(robot_dir, "overrides.toml")):
        cfg.update(read_toml(path))
    return cfg


def section(root, name):
    sec = root.get(name, {})
    assert isinstance(sec, dict), f"[{name}] is not a table"
    return sec


def test_go2_version_tree_exists():
    for name in ("versionlist.toml", "hardware.toml", "threads.toml"):
        path = os.path.join(VERSIONS, name)
        assert os.path.exists(path), f"missing {path}"
    vlist = read_toml(os.path.join(VERSIONS, "versionlist.toml"))
    assert vlist["versionconfig"]["version_name"] == "go2"


def test_robot_variants_exist_and_parse():
    for robot_dir in (ROBOT_REAL, ROBOT_LOOP):
        for name in ("robotlist.toml", "overrides.toml",
                     "calibration_params.toml"):
            path = os.path.join(robot_dir, name)
            assert os.path.exists(path), f"missing {path}"
    # robotlist.toml contains the project's %include extension (not plain
    # TOML), so check its metadata textually.
    for robot_dir, text in (
            (ROBOT_REAL, open(os.path.join(ROBOT_REAL,
                                           "robotlist.toml")).read()),
            (ROBOT_LOOP, open(os.path.join(ROBOT_LOOP,
                                           "robotlist.toml")).read())):
        assert 'version_name = "go2"' in text, robot_dir


def test_unitree_sdk2_section_contract():
    for robot_dir, domain in ((ROBOT_REAL, 0), (ROBOT_LOOP, 1)):
        root = variant_config(robot_dir)
        cfg = section(root, "unitree_sdk2")
        assert cfg["domain_id"] == domain, robot_dir
        assert cfg["lowcmd_topic"] == "rt/lowcmd"
        assert cfg["lowstate_topic"] == "rt/lowstate"
        assert cfg["motor_cmd_mode"] == 1
        assert len(cfg["joint_signs"]) == 12
        assert cfg["joint_signs"] == EXPECTED_SIGNS, (
            f"{robot_dir}: joint_signs must match the tested defaults "
            "(UnitreeJointMap.hh / test_unitree_joint_map.cc)"
        )
        assert len(cfg["joint_offsets"]) == 12
        assert cfg["joint_offsets"] == EXPECTED_OFFSETS
        assert cfg["state_timeout_us"] > 0


def test_real_robot_gating_differs_from_loopback():
    real = section(variant_config(ROBOT_REAL), "unitree_sdk2")
    loop = section(variant_config(ROBOT_LOOP), "unitree_sdk2")
    # The motion-service release exists only on the real robot; calling it
    # in loopback would just block on timeouts.
    assert real["release_motion_service"] is True
    assert loop["release_motion_service"] is False
    assert real["network_interface"] != "lo"
    assert loop["network_interface"] == "lo"


def test_real_robot_supervisor_is_operator_gated():
    sup = section(variant_config(ROBOT_REAL), "supervisor")
    assert sup["exit_time"] <= 0, "hardware must not use the eval cutoff"
    assert sup["auto_transitions"] is False, (
        "hardware transitions must be operator-driven (MdlGo2Safety)"
    )
    est = section(variant_config(ROBOT_REAL), "state_estimator")
    assert est["state_source"] == "estimator", (
        '"noisy_truth" silently falls back to the KF on hardware; be explicit'
    )


def test_loopback_is_scripted():
    sup = section(variant_config(ROBOT_LOOP), "supervisor")
    assert sup["auto_transitions"] is True, (
        "loopback Stage 4 drives the state machine with the auto chain"
    )


def test_torque_limits_not_duplicated():
    for robot_dir in (ROBOT_REAL, ROBOT_LOOP):
        cfg = section(variant_config(robot_dir), "unitree_sdk2")
        assert "max_torque" not in cfg, (
            f"{robot_dir}: torque limits come from "
            "[control_parameters].max_torque only"
        )
    control = section(read_toml(os.path.join(REPO, "config", "default",
                                "control_params.toml")),
                      "control_parameters")
    assert control["max_torque"] == [23.7, 23.7, 45.43]


def test_rl_joint_pd_parity_constants():
    expected_defaults = [
        -0.1, -0.8, 1.5, 0.1, -0.8, 1.5, -0.1, -1.0, 1.5, 0.1, -1.0, 1.5,
    ]
    for robot_dir in (ROBOT_REAL, ROBOT_LOOP):
        rl = section(variant_config(robot_dir), "rl_joint_pd")
        assert rl["stiffness"] == 20.0
        assert rl["damping"] == 0.5
        assert rl["action_scale"] == 0.25
        assert rl["default_joint_positions"] == expected_defaults


def test_controller_dt_is_500hz_for_go2():
    control = section(read_toml(os.path.join(REPO, "config", "default",
                                "control_params.toml")),
                      "control_parameters")
    assert abs(control["controller_dt"] - 0.002) < 1e-12, (
        "the Go2 low-level stream requires controller_dt = 0.002 s"
    )


def test_urdf_path_set_for_hardware():
    # MdlLegController/MdlStateEstimator read the URDF from [simulation];
    # without it they fall back to a hardcoded container path.
    for robot_dir in (ROBOT_REAL, ROBOT_LOOP):
        sim = section(variant_config(robot_dir), "simulation")
        urdf = os.path.normpath(os.path.join(REPO, "bin",
                                             sim["urdf_path"]))
        assert os.path.exists(urdf), f"{robot_dir}: urdf_path does not resolve"


def test_launcher_scripts_installed():
    src = os.path.join(REPO, "scripts")
    for name in ("go2.sh", "go2_sim.sh", "go2bench.sh", "go2bench_sim.sh"):
        assert os.path.exists(os.path.join(src, name)), \
        f"missing launcher {name}"


def test_go2_safety_parity():
    """The two go2 configs must agree on the enforced safety limits
    ([go2_safety] is read by MdlGo2Safety); only the deadman differs
    deliberately -- there is no remote in loopback."""
    real = section(variant_config(ROBOT_REAL), "go2_safety")
    loop = section(variant_config(ROBOT_LOOP), "go2_safety")
    for key in ("fall_roll", "fall_pitch", "fall_height",
                "fall_height_policy", "max_vx", "max_vy", "max_wz"):
        assert key in real, f"unitree_go2 missing [go2_safety] {key}"
        assert key in loop, f"loopback missing [go2_safety] {key}"
        assert real[key] == loop[key], f"[go2_safety] {key} diverged"
    assert real.get("deadman_required") is True
    assert loop.get("deadman_required") is False
