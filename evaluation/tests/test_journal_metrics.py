import csv
import math

import pytest

from evaluation import journal_metrics as J
from evaluation.core import metrics as M
from evaluation.core import trace as T


def _row(t, *, x=None, x_error=0.1, yaw=0.0, yaw_cmd=0.0,
         torque=10.0, velocity=2.0):
    x = 0.8 * t if x is None else x
    row = {
        M.SIM_TIME_COL: str(t),
        M.ONSET_COLUMN: "0.0",
        M.COL_Z: "0.3",
        M.COL_ROLL: "0.0",
        M.COL_PITCH: "0.0",
        M.COL_YAW: str(yaw),
        M.COL_VX: "0.8",
    }
    actual_pos = (x, 0.0, 0.3)
    desired_pos = (x - x_error, 0.0, 0.3)
    actual_rpy = (0.0, 0.0, yaw)
    desired_rpy = (0.0, 0.0, yaw_cmd)
    for i in range(3):
        row[M.COL_POS.format(i)] = str(actual_pos[i])
        row[M.COL_POS_CMD.format(i)] = str(desired_pos[i])
        row[M.COL_RPY.format(i)] = str(actual_rpy[i])
        row[M.COL_RPY_CMD.format(i)] = str(desired_rpy[i])
    for i in range(4):
        row[M.COL_CONTACT.format(i)] = "1.0"
    for i in range(12):
        row[M.COL_JOINT_TAU.format(i)] = str(torque)
        row[M.COL_JOINT_VEL.format(i)] = str(velocity)
    return row


def test_speed_metrics_are_scored_against_the_commanded_speed():
    rows = [_row(0.1 * i) for i in range(56)]
    for row in rows:
        row[M.COL_VX] = "0.5"

    at_command = M.compute_metrics(rows, vx_desired=0.5)
    at_default = M.compute_metrics(rows)

    assert at_command["vx_rmse"] == pytest.approx(0.0)
    assert at_command["recovered"] == 1
    assert at_default["vx_rmse"] == pytest.approx(0.3)
    assert at_default["recovered"] == 0


def test_compute_metrics_adds_tracking_effort_and_mechanical_cot():
    rows = [_row(0.0), _row(2.75), _row(5.5)]

    result = M.compute_metrics(rows)

    assert result["survived"] == 1
    assert result["tracking_pos_rmse_x_m"] == pytest.approx(0.1)
    assert result["tracking_pos_iae_x_m_s"] == pytest.approx(0.55)
    assert result["tracking_rpy_rmse_yaw_rad"] == pytest.approx(0.0)
    assert math.isnan(result["tracking_settling_time_s"])
    assert result["torque_rms_Nm"] == pytest.approx(10.0)
    assert result["torque_p95_abs_Nm"] == pytest.approx(10.0)
    assert result["torque_peak_abs_Nm"] == pytest.approx(10.0)
    assert result["torque_saturation_fraction"] == pytest.approx(0.0)
    assert result["mech_power_abs_mean_W"] == pytest.approx(240.0)
    assert result["mech_energy_abs_J"] == pytest.approx(1320.0)
    assert result["horizontal_displacement_m"] == pytest.approx(4.4)
    expected_cot = 1320.0 / (M.ROBOT_MASS_KG * M.GRAVITY_M_S2 * 4.4)
    assert result["mechanical_cot_abs"] == pytest.approx(expected_cot, abs=1e-6)
    assert M.nonfinite_required_journal_metrics(result) == []


def _with_truth(row, *, z=0.3, roll=0.0, pitch=0.0, contact=0.0):
    for i, value in enumerate((0.0, 0.0, z)):
        row[M.COL_TRUTH_POS.format(i)] = str(value)
    for i, value in enumerate((roll, pitch, 0.0)):
        row[M.COL_TRUTH_RPY.format(i)] = str(value)
    for i, value in enumerate((0.8, 0.0, 0.0)):
        row[M.COL_TRUTH_VEL.format(i)] = str(value)
    row[M.COL_TRUTH_BASE_CONTACT] = str(contact)
    return row


@pytest.mark.parametrize("kwargs, reason", [
    ({"contact": 1.01}, "base_contact"),
    ({"roll": 0.81}, "attitude"),
    ({"pitch": 1.01}, "attitude"),
])
def test_common_fall_v1_uses_truth_for_every_controller(kwargs, reason):
    rows = [_with_truth(_row(0.0)), _with_truth(_row(5.5), **kwargs)]

    result = M.compute_metrics(rows)

    assert result["survived"] == 0
    assert result["failure_criterion"] == M.COMMON_FALL_VERSION
    assert result["failure_reason"] == reason


def test_common_fall_v1_does_not_use_the_legacy_estimated_height_band():
    rows = [_with_truth(_row(0.0), z=0.19),
            _with_truth(_row(5.5), z=0.19)]

    result = M.compute_metrics(rows)

    assert result["survived"] == 1
    assert result["failure_reason"] == "none"


def test_recovery_requires_a_sustained_external_command_match():
    rows = []
    for t, vx in ((0.0, 0.0), (0.25, 0.8), (0.75, 0.8), (5.5, 0.8)):
        row = _with_truth(_row(t))
        row[M.COL_TRUTH_VEL.format(0)] = str(vx)
        rows.append(row)

    result = M.compute_metrics(rows)

    assert result["recovered"] == 1
    assert result["recovery_time_s"] == pytest.approx(0.25)
    assert result["terminal_velocity_error_m_s"] == pytest.approx(0.0)


def test_orientation_tracking_wraps_at_pi_and_can_settle():
    rows = [
        _row(0.0, x_error=0.0, yaw=math.pi - 0.01,
             yaw_cmd=-math.pi + 0.01),
        _row(5.5, x_error=0.0, yaw=math.pi - 0.01,
             yaw_cmd=-math.pi + 0.01),
    ]

    result = M.compute_metrics(rows)

    assert result["tracking_rpy_rmse_yaw_rad"] == pytest.approx(0.02)
    assert result["tracking_settling_time_s"] == pytest.approx(0.0)


def test_trace_archives_effort_channels():
    for i in range(12):
        assert M.COL_JOINT_TAU.format(i) in T.TRACE_COLS_COMMON
        assert M.COL_JOINT_VEL.format(i) in T.TRACE_COLS_COMMON
        assert f"MdlLegController_tau_ff[{i}]" in T.TRACE_COLS_COMMON


def test_joint_pd_tracking_integrates_logged_body_command():
    rows = []
    for t in (0.0, 2.75, 5.5):
        row = _row(t, x=0.8 * t, x_error=0.0)
        for i in range(3):
            row.pop(M.COL_POS_CMD.format(i))
            row.pop(M.COL_RPY_CMD.format(i))
            row[M.COL_CMD_VEL_PD.format(i)] = str((0.8, 0.0, 0.0)[i])
        row[M.COL_Z] = "0.25"
        row[M.COL_POS.format(2)] = "0.25"
        rows.append(row)

    result = M.compute_metrics(rows)

    assert result["tracking_pos_rmse_x_m"] == pytest.approx(0.0)
    assert result["tracking_pos_rmse_z_m"] == pytest.approx(0.0)
    assert result["tracking_rpy_rmse_yaw_rad"] == pytest.approx(0.0)
    assert result["tracking_settling_time_s"] == pytest.approx(0.0)
    assert M.nonfinite_required_journal_metrics(result) == []


def test_trace_archives_joint_pd_command_and_targets():
    for i in range(3):
        assert M.COL_CMD_VEL_PD.format(i) in T.TRACE_COLS_RL
    for i in range(12):
        assert f"MdlRLJointPD_q_des[{i}]" in T.TRACE_COLS_RL


def test_required_journal_metrics_detect_missing_instrumentation():
    result = M.compute_metrics([
        {key: value for key, value in _row(0.0).items()
         if "joint_tau_mapped" not in key},
        {key: value for key, value in _row(5.5).items()
         if "joint_tau_mapped" not in key},
    ])

    missing = M.nonfinite_required_journal_metrics(result)

    assert "torque_rms_Nm" in missing
    assert "mech_energy_abs_J" in missing


def test_load_episodes_excludes_incomplete_cells(monkeypatch, tmp_path):
    run = tmp_path / "paper_run" / "wbic"
    complete = run / "fwd_20Ns"
    partial = run / "fwd_24Ns"
    complete.mkdir(parents=True)
    partial.mkdir(parents=True)
    fields = ["run", "survived", "mech_power_abs_mean_W",
              "mech_power_positive_mean_W", "metric_window_duration_s"]
    for path, count in ((complete / "summary.csv", 3),
                        (partial / "summary.csv", 2)):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for i in range(count):
                writer.writerow({"run": i + 1, "survived": 1})
    monkeypatch.setattr(J.R, "RESULTS_DIR", tmp_path)

    episodes, expected, excluded = J.load_episodes("paper_run")

    assert expected == 3
    assert len(episodes) == 3
    assert excluded == [{
        "controller": "wbic", "cell": "fwd_24Ns",
        "rows": 2, "expected_rows": 3, "reason": "incomplete_rows",
    }]


def test_load_episodes_keeps_only_common_controller_cells(monkeypatch, tmp_path):
    fields = ["episode", "survived"]
    for controller, cells in {
        "wbic": ("fwd_20Ns", "fwd_24Ns"),
        "rl_ours": ("fwd_20Ns",),
    }.items():
        for cell in cells:
            path = tmp_path / "paper_run" / controller / cell / "summary.csv"
            path.parent.mkdir(parents=True)
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({"episode": 1, "survived": 1})
    monkeypatch.setattr(J.R, "RESULTS_DIR", tmp_path)

    episodes, expected, excluded = J.load_episodes("paper_run")

    assert expected == 1
    assert {(row["controller"], row["cell"]) for row in episodes} == {
        ("wbic", "fwd_20Ns"), ("rl_ours", "fwd_20Ns")
    }
    assert excluded == [{
        "controller": "wbic", "cell": "fwd_24Ns", "rows": 1,
        "expected_rows": 1, "reason": "unmatched_comparison_cell",
    }]


def test_recovery_energy_uses_controller_matched_noforce_power():
    episodes = [
        {
            "controller": "wbic", "condition": "noforce",
            "mech_power_abs_mean_W": 100.0,
            "mech_power_positive_mean_W": 60.0,
            "metric_window_duration_s": 5.0,
            "mech_energy_abs_J": 500.0,
            "mech_energy_positive_J": 300.0,
        },
        {
            "controller": "wbic", "condition": "disturbance",
            "mech_power_abs_mean_W": 140.0,
            "mech_power_positive_mean_W": 80.0,
            "metric_window_duration_s": 5.0,
            "mech_energy_abs_J": 700.0,
            "mech_energy_positive_J": 400.0,
        },
    ]

    baseline = J.add_recovery_energy(episodes)

    assert baseline == {"wbic": (100.0, 60.0)}
    assert episodes[1]["recovery_energy_excess_abs_J"] == pytest.approx(200.0)
    assert episodes[1]["recovery_energy_excess_positive_J"] == pytest.approx(100.0)


def test_torque_saturation_is_scored_per_joint():
    """A knee at 45.43 N.m is saturated; an abad at 45.43 is impossible.

    The former scalar 65.0 limit reported zero saturation for every joint,
    because no joint's real limit reaches 0.99 * 65.
    """
    assert list(M.TORQUE_LIMIT_NM) == [23.7, 23.7, 45.43]

    # 12 joints, [abad, hip, knee] x 4. Saturate only the knees.
    saturated = []
    for leg in range(4):
        saturated.extend([0.0, 0.0, 45.43])

    rows = []
    for step in range(3):
        row = _row(step * 0.5)
        for joint in range(12):
            row[M.COL_JOINT_TAU.format(joint)] = str(saturated[joint])
            row[M.COL_JOINT_VEL.format(joint)] = "0.0"
        rows.append(row)

    out = M.compute_metrics(rows)
    assert out["torque_saturation_fraction"] == pytest.approx(4 / 12)
