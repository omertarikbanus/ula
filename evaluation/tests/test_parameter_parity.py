"""Static parity: the shared parameters agree across every config file.

These read the files rather than the running system, so they are fast and
catch drift at commit time. The runtime counterpart is evaluation/parity_check.py.
"""

from pathlib import Path

import pytest

from evaluation.core import configscan
from evaluation.core import metrics as M

ULA_ROOT = Path(__file__).resolve().parents[2]
REPO = ULA_ROOT / "src" / "controller"
EVAL_DIR = ULA_ROOT / "evaluation"
DEFAULT_DIR = REPO / "config" / "default"
SIM_DIR = REPO / "config" / "robots" / "sim"
MODEL_DIR = REPO / "models" / "go2"

# Unitree Go2, in this codebase's [abad, hip, knee] joint order.
GO2_TORQUE_NM = [23.7, 23.7, 45.43]

# WBC overlays inherit the shared WBIC gains. The Rudin arm deliberately uses
# joint PD, so its controller gains/command clamp are separable; plant-level
# parity is checked independently below.
RL_CONFIGS = sorted(p.name for p in SIM_DIR.glob("envpool*.toml")
                    if "rudin" not in p.name)


def _shared(name):
    return configscan.read_config(SIM_DIR / name, search_dirs=[DEFAULT_DIR])


def test_default_torque_limit_is_go2():
    config = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert config["control_parameters"]["max_torque"] == GO2_TORQUE_NM


@pytest.mark.parametrize("name", RL_CONFIGS)
def test_rl_configs_do_not_override_torque(name):
    text = (SIM_DIR / name).read_text()
    assert "max_torque" not in text, (
        f"{name} overrides max_torque; it is a shared parameter and belongs "
        f"only in config/default/control_params.toml"
    )


SCENES = ("scene.xml", "scene_rough.xml")


@pytest.mark.parametrize("scene", SCENES)
def test_mjcf_forcerange_matches_go2(scene):
    ranges = configscan.mjcf_actuator_forceranges(MODEL_DIR / scene)
    assert len(ranges) == 12, f"expected 12 actuators, found {len(ranges)}"
    for joint, span in ranges.items():
        if "abad" in joint:
            expected = GO2_TORQUE_NM[0]
        elif "hip" in joint:
            expected = GO2_TORQUE_NM[1]
        elif "knee" in joint:
            expected = GO2_TORQUE_NM[2]
        else:
            pytest.fail(f"unrecognised actuator joint {joint}")
        assert span == [-expected, expected], f"{joint}: {span}"


# [user_parameters] keys that describe the shared lower-level controller.
SHARED_USER_KEYS = [
    "Kp_body", "Kd_body",
    "Kp_ori", "Kd_ori",
    "Kp_foot", "Kd_foot",
    "Kp_joint", "Kd_joint",
]


@pytest.mark.parametrize("name", RL_CONFIGS)
def test_rl_config_inherits_shared_control_params(name):
    """The RL overlay must resolve the same shared values as the MBC path."""
    baseline = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    rl = _shared(name)
    for key in SHARED_USER_KEYS:
        assert key in rl.get("user_parameters", {}), (
            f"{name} does not resolve user_parameters.{key}; it is missing the "
            f"%include of ../default/control_params.toml"
        )
        assert rl["user_parameters"][key] == baseline["user_parameters"][key], (
            f"{name} disagrees with control_params.toml on {key}"
        )
    assert rl["control_parameters"]["max_torque"] == GO2_TORQUE_NM


SIM_MU = 1.0
CONTROLLER_MU = 0.45      # tuned controller value, NOT a ratio of SIM_MU


def test_controller_mu_is_configured_with_margin():
    config = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert config["user_parameters"]["contact_mu"] == CONTROLLER_MU
    # contact_mu is a TUNED property of the MPC/WBIC stack, not a fixed fraction
    # of plant friction. Raising it to 0.75*SIM_MU when the plant moved to 1.0
    # measured 5/10 no-push survival against 10/10 at 0.45 (2026-09-12), so the
    # only invariant enforced here is that the cone stays inside the plant.
    assert 0.0 < CONTROLLER_MU < SIM_MU


@pytest.mark.parametrize("scene, ground", [("scene.xml", ["floor"]),
                                           ("scene_rough.xml", ["floor", "terrain"])])
def test_sim_friction_is_explicit_on_both_contact_surfaces(scene, ground):
    """Both contact surfaces must state the plant friction explicitly."""
    frictions = configscan.mjcf_geom_frictions(MODEL_DIR / "robot.xml")
    frictions.update(configscan.mjcf_geom_frictions(MODEL_DIR / scene))
    for name in ["go2/foot_1", "go2/foot_2", "go2/foot_3", "go2/foot_4", *ground]:
        assert name in frictions, f"{name} does not set friction explicitly"
        assert frictions[name][0] == SIM_MU, f"{name}: {frictions[name]}"


BODY_HEIGHT_M = 0.32


def test_body_height_is_configured():
    config = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert config["user_parameters"]["body_height"] == BODY_HEIGHT_M


def test_body_height_is_not_hardcoded_in_either_controller():
    """Both pipelines must read the knob, not carry their own constant."""
    mpc = (REPO / "src/controllers/mpc/convex/ConvexMPCLocomotion.cpp").read_text()
    assert "_body_height = 0.3;" not in mpc, (
        "the MINI_CHEETAH robot-type switch still forces 0.3"
    )
    rl = (REPO / "src/modules/MdlRLLocomotionState.cc").read_text()
    assert "_reset_body_height = state.position[2]" not in rl, (
        "the RL path still derives its height from the spawn pose"
    )


FLOATING_BASE_WEIGHT = 50.0


def test_floating_base_weight_is_shared_and_equal():
    """Separable by design, but it must be EQUAL whenever the two are compared."""
    baseline = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert baseline["user_parameters"]["floating_base_weight"] == FLOATING_BASE_WEIGHT
    rl = _shared("envpool.toml")
    effective = rl.get("rl_command_source", {}).get(
        "floating_base_weight",
        rl["user_parameters"]["floating_base_weight"],
    )
    assert effective == FLOATING_BASE_WEIGHT, (
        f"envpool.toml resolves floating_base_weight={effective}, "
        f"but the baseline uses {FLOATING_BASE_WEIGHT}"
    )


def test_floating_base_weight_is_not_hardcoded():
    states = (REPO / "src/supervisor/SupervisorStates.cc").read_text()
    assert "setFloatingBaseWeight(1000.0f)" not in states
    assert "setFloatingBaseWeight(50.0f)" not in states


import xml.etree.ElementTree as ET

TIMESTEP_S = 0.001
CONTROLLER_DT_S = 0.002


@pytest.mark.parametrize("scene", SCENES)
def test_model_declares_its_timestep(scene):
    """Physics fidelity. Independent of the control rate: the baseline falls at
    a 2 ms integration step and is healthy at 1 ms (10/10 vs 1/10 undisturbed).
    """
    root = ET.parse(MODEL_DIR / scene).getroot()
    options = [o.get("timestep") for o in root.iter("option") if o.get("timestep")]
    assert options, f"{scene} does not declare <option timestep=...>"
    assert float(options[0]) == TIMESTEP_S


def test_both_pipelines_take_the_control_period_from_config():
    """Control rate must not be coupled to the integrator.

    Deriving the period from the model timestep meant MuJoCo could not be
    integrated finer without also changing the control rate -- the defect that
    made T7 look like a control-rate change when it was a physics-fidelity one.
    Both runtimes share quadruped::applyControllerPeriod(), which reads
    [control_parameters] controller_dt. Sharing one helper also means every
    hardware backend adopts the configured period; previously the adoption
    was sim-only and hardware ran at rtcore's default rate.
    """
    helper = (REPO / "src/core/ControllerPeriod.cc").read_text()
    assert 'getConfigTable( "control_parameters"' in helper \
        or 'getConfigTable("control_parameters"' in helper, (
            "ControllerPeriod.cc does not read the control period from config"
        )
    assert "controller_dt" in helper, \
        "ControllerPeriod.cc does not read controller_dt"

    for rel in ("src/supervisor/main.cc", "src/core/RLPipelineRuntime.cc"):
        src = (REPO / rel).read_text()
        assert "applyControllerPeriod" in src, (
            f"{rel} does not take the control period from config via "
            "quadruped::applyControllerPeriod(), so its control rate is "
            "coupled to the MuJoCo timestep"
        )


def test_pd_policy_observation_uses_estimator_and_motor_measurements():
    """The end-to-end arm may use truth for labels, never for policy input."""
    pd = (ULA_ROOT / "src" / "rl_env" /
          "quadruped_pd.h").read_text()
    observed = pd.split("PDBase ComputeObservedBase() const", 1)[1]
    observation = pd.split("void ComputeObservation(const PDBase& b)", 1)[1]
    assert "runtime_->stateEstimate()" in observed
    assert "runtime_->legController()" in observation
    assert "ComputeObservation(const SimRobotState" not in pd


def test_robustness_surface_override_is_explicit_and_off_by_default():
    simulation = (SIM_DIR / "simulation.toml").read_text()
    driver = (REPO / "src/hardware/mujocohw/MdlSimDriver.cc").read_text()
    assert "evaluation_friction = -1.0" in simulation
    assert 'getDouble("evaluation_friction", -1.0)' in driver


def test_control_period_matches_across_configs():
    """controller_dt is the single source for the period; keep the copies equal."""
    import tomllib
    for rel, section in (("config/default/control_params.toml", "control_parameters"),
                         ("config/robots/sim/envpool.toml", "control_parameters")):
        text = "".join(l for l in (REPO / rel).read_text().splitlines(keepends=True)
                       if not l.lstrip().startswith("%include"))
        assert tomllib.loads(text)[section]["controller_dt"] == CONTROLLER_DT_S, rel


def test_controller_paths_do_not_read_unperturbed_truth():
    """No active config may feed the controller raw simulator truth.

    `cheater_mode` was replaced by the three-valued `state_source`; the
    invariant is unchanged, so "truth" is what must not appear. "estimator"
    and "noisy_truth" both give the controller a degraded state.
    """
    # envpool.toml resolves simulation.toml too, so an override there shows up.
    for rel in ("config/default/control_params.toml",
                "config/robots/sim/envpool.toml"):
        config = configscan.read_config(REPO / rel, search_dirs=[DEFAULT_DIR])
        estimator = config["state_estimator"]
        assert "cheater_mode" not in estimator, (
            f"{rel} still sets the retired cheater_mode key; use state_source")
        assert estimator["state_source"] in ("estimator", "noisy_truth"), rel


def test_truth_channels_are_in_the_supervisor_log_allowlist():
    """The channels common_fall_v1 scores on must reach the CSV.

    Two gates decide whether a channel is logged: MdlSimDriver must register it,
    AND supervisor.toml's `vars` allow-list must name it. Miss the second and
    the column silently disappears -- whereupon metrics.py falls back to the
    legacy height band and the run is scored by the wrong rule with no warning.
    That is exactly what happened to the WBIC arm before 2026-09-12, while the
    RL arm kept using common_fall_v1, so the two were scored differently.
    """
    text = (REPO / "config" / "default" / "supervisor.toml").read_text()
    required = [M.COL_TRUTH_POS, M.COL_TRUTH_RPY, M.COL_TRUTH_VEL]
    names = [t.format(0).split("[")[0] for t in required]
    names.append(M.COL_TRUTH_BASE_CONTACT)
    for name in names:
        assert f'"{name}"' in text, (
            f"{name} is registered but missing from supervisor.toml's vars "
            f"allow-list; survival would silently be scored by the legacy rule")


def test_common_sensor_noise_is_enabled_at_the_hardware_interface():
    config = configscan.read_config(SIM_DIR / "simulation.toml",
                                    search_dirs=[DEFAULT_DIR])
    sim = config["simulation"]
    assert sim["sensor_noise_enable"] is True
    for key in ("sensor_joint_position_noise", "sensor_joint_velocity_noise",
                "sensor_imu_orientation_noise", "sensor_imu_gyro_noise",
                "sensor_imu_accel_noise"):
        assert sim[key] > 0.0
    driver = (REPO / "src/hardware/mujocohw/MdlSimDriver.cc").read_text()
    assert "_sensorNoise(_joint_position_noise)" in driver
    assert "_sensorNoise(_imu_orientation_noise)" in driver


def test_evaluator_truth_is_logged_but_not_used_as_controller_state():
    driver = (REPO / "src/hardware/mujocohw/MdlSimDriver.cc").read_text()
    metrics = (EVAL_DIR / "core/metrics.py").read_text()
    assert '"truth_base_contact_force_norm"' in driver
    assert "COL_TRUTH_BASE_CONTACT" in metrics


# The RL interface dimensions are declared independently in three places and
# there is no build-time coupling between them: envpool sizes the gym spaces,
# MdlRLCommandSource sizes the action buffer it decodes, and RLPipelineRuntime
# sizes the actor/debug-log arrays. EnvPool appends simulator-only values for
# Delta's critic. A silent disagreement truncates data, so pin both widths.
ACTION_DIM = 25
ACTOR_OBS_DIM = 54
PRIVILEGED_OBS_DIM = 7
OBS_DIM = 61
REWARD_TERMS = 9
PD_ACTION_DIM = 12
PD_OBS_DIM = 48

ENVPOOL_GYM_DIR = ULA_ROOT / "src" / "rl_env"
ENVPOOL_QUADRUPED_WBC = ENVPOOL_GYM_DIR / "quadruped_wbc.h"
ENVPOOL_QUADRUPED_PD = ENVPOOL_GYM_DIR / "quadruped_pd.h"


def _envpool_header(path):
    """An env header, or a skip -- but never a silent pass on a rename.

    This guarded on `humanoid.h` existing, so renaming the file would have
    turned the whole parity check into a skip instead of a failure. The
    skip is now conditioned on the envpool checkout being absent, which is
    the case it was actually written for.
    """
    if not ENVPOOL_GYM_DIR.is_dir():
        pytest.skip("src/rl_env not present")
    assert path.exists(), (
        f"envpool is checked out but {path.name} is missing; "
        "was the env header renamed again?"
    )
    return path


def _envpool_env_header():
    """The WBC (residual) env header."""
    return _envpool_header(ENVPOOL_QUADRUPED_WBC)


def _envpool_pd_header():
    """The joint-PD (Rudin) env header, split out of quadruped_wbc.h."""
    return _envpool_header(ENVPOOL_QUADRUPED_PD)


def _constants(path, names):
    import re
    text = path.read_text()
    out = {}
    for name in names:
        m = re.search(rf"{name}\s*=\s*(\d+)\s*;", text)
        assert m, f"{path.name} does not declare {name}"
        out[name] = int(m.group(1))
    return out


def test_rl_action_and_obs_dims_agree_across_the_interface():
    quad = _constants(
        REPO / "include" / "supervisor" / "RLPipelineRuntime.hh",
        ["kActionDim", "kObsDim", "kRewardTermDim"],
    )
    src = _constants(
        REPO / "include" / "modules" / "MdlRLCommandSource.hh",
        ["kPolicyActionDim"],
    )
    assert quad["kActionDim"] == ACTION_DIM
    assert quad["kObsDim"] == ACTOR_OBS_DIM
    assert quad["kRewardTermDim"] == REWARD_TERMS
    assert src["kPolicyActionDim"] == ACTION_DIM

    env = _constants(
        _envpool_env_header(),
        ["kActionDim", "kActorObservationDim", "kPrivilegedObservationDim",
         "kObservationDim", "kNumTerms"],
    )
    assert env["kActionDim"] == ACTION_DIM
    assert env["kActorObservationDim"] == ACTOR_OBS_DIM
    assert env["kPrivilegedObservationDim"] == PRIVILEGED_OBS_DIM
    assert env["kObservationDim"] == OBS_DIM
    assert env["kNumTerms"] == REWARD_TERMS


def test_joint_pd_dimensions_and_default_pose_are_config_derived():
    import re

    header = _envpool_pd_header().read_text()
    match = re.search(r"struct PDConstants\s*\{(.*?)\};", header, re.S)
    assert match, "PDConstants is missing from the EnvPool environment"
    pd = _constants_from_text(match.group(1), ["kActionDim", "kObservationDim"])
    assert pd == {"kActionDim": PD_ACTION_DIM,
                  "kObservationDim": PD_OBS_DIM}
    # The Go2 MJCF is the single source of truth for actuator force limits.
    # The PD env must not re-declare or clamp them from code, or the plant can
    # silently diverge from the model the other arms run against. The values
    # themselves are guarded by test_mjcf_forcerange_matches_go2.
    assert "kTorqueLimits" not in header
    assert "setActuatorForceLimits" not in header

    config = _shared("envpool_train_rudin.toml")
    assert config["simulation"]["initial_leg_joint_deg"] == [10.0, -50.0, 90.0]
    joint_pd = config["rl_joint_pd"]
    assert joint_pd["stiffness"] == 20.0
    assert joint_pd["damping"] == 0.5
    assert joint_pd["action_scale"] == 0.25
    assert joint_pd["default_joint_positions"] == [
        -0.1, -0.8, 1.5,
         0.1, -0.8, 1.5,
        -0.1, -1.0, 1.5,
         0.1, -1.0, 1.5,
    ]
    assert "kInitHeight = 0.42" in match.group(1)
    assert "kSoftDofPosLimit = 0.9" in match.group(1)
    module = (REPO / "src/modules/MdlRLJointPD.cc").read_text()
    assert 'getArray("initial_leg_joint_deg"' in module
    assert 'getArray("default_joint_positions"' in module


def _constants_from_text(text, names):
    import re
    out = {}
    for name in names:
        match = re.search(rf"{name}\s*=\s*(\d+)\s*;", text)
        assert match, f"constant {name} is missing"
        out[name] = int(match.group(1))
    return out


def test_rl_reward_tracks_the_configured_body_height():
    """The reward reference must be the controller's knob, not a private copy.

    Beta3's whole `down`-axis loss traces to three heights coexisting: the RL
    reward asked 0.35 (an envpool-side default nothing overrode), the controller
    commanded 0.32, and the floor was 0.20.
    """
    text = _envpool_env_header().read_text()
    assert "reset_body_height" not in text, (
        "envpool still carries its own stance-height constant"
    )
    assert "runtime_->nominalBodyHeight()" in text, (
        "the reward reference is not sourced from user_parameters.body_height"
    )
