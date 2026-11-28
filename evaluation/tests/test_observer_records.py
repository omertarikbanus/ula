"""Pure mapping tests for the read-only Go2 observer (no display or files).

The observer's contract: exported fields are mapped, absent fields stay
absent, and the displayed controller mode comes from the observed supervisor
state rather than from the presence of policy columns.
"""

from pathlib import Path

import pytest

from evaluation.hardware.observer import records as R
from evaluation.hardware.observer.sources import CsvTelemetrySource


def status_record(**overrides):
    record = {
        "t": 12.5,
        "demo": True,
        "session": 7,
        "supervisor_state": "LOCOMOTION",
        "control_mode": "LOCOMOTION",
        "operator": {
            "present": True,
            "reader_alive": True,
            "fresh": True,
            "session": 7,
            "sequence": 421,
            "sample_age_s": 0.012,
            "buttons": 0x100,
            "new_frame": True,
            "sticks": [0.4, 0.0, 0.0, -0.1],
            "triggers": [0.0, 0.0],
        },
        "arbiter": {
            "enabled": True,
            "mode": "LOCOMOTION",
            "latched": False,
            "latch": "none",
            "owner": "operator_arbiter",
            "armed": True,
            "input_accepted": True,
            "plant_healthy": True,
        },
        "plant": {
            "healthy": True,
            "driver_fresh": True,
            "estop_flags": 0,
            "height": 0.281,
            "roll": 0.01,
            "pitch": -0.02,
            "state_age_us": 340.0,
            "lowcmd_hz": 486.0,
            "max_gap_ms": 4.1,
            "overrun_count": 2,
        },
        "command": [0.5, 0.0, 0.0],
        "body": [0.48, 0.01, 0.0],
        "contacts": [1.0, 1.0, 0.0, 0.0],
        "motor": {"tau": [0.1 * i for i in range(12)], "tau_source": "wire"},
    }
    record.update(overrides)
    return record


def test_status_record_maps_every_exported_field():
    frame, error = R.frame_from_status(status_record())
    assert error is None
    assert frame.t == 12.5
    assert frame.supervisor_state == "LOCOMOTION"
    assert frame.controller == "MPC + WBIC"
    assert frame.demo is True
    assert frame.operator.session == 7
    assert frame.operator.sequence == 421
    assert frame.operator.sample_age_s == pytest.approx(0.012)
    assert frame.arbiter.mode == "LOCOMOTION"
    assert frame.arbiter.latch == "none"
    assert frame.arbiter.owner == "operator_arbiter"
    assert frame.plant.height == pytest.approx(0.281)
    assert frame.motor.tau[11] == pytest.approx(1.1)
    assert frame.command_vel == (0.5, 0.0, 0.0)
    assert frame.body_vel == (0.48, 0.01, 0.0)
    assert frame.contacts == (1.0, 1.0, 0.0, 0.0)
    assert frame.missing == frozenset()


def test_status_absent_fields_are_reported_not_defaulted():
    frame, error = R.frame_from_status({"t": 1.0})
    assert error is None
    assert frame.supervisor_state is None
    assert frame.controller is None
    assert frame.plant.height is None
    assert frame.motor.tau is None
    assert frame.command_vel is None
    assert frame.contacts is None
    assert {"input_session", "input_sequence", "arbiter", "plant",
            "motor_tau", "command_velocity", "body_velocity",
            "contacts"} <= frame.missing
    assert frame.demo is False


def test_status_rejects_nonfinite_time_and_ignores_unknown_keys():
    frame, error = R.frame_from_status({"t": float("nan")})
    assert frame is None and "t" in error
    frame, error = R.frame_from_status(
        {"t": 2.0, "unknown_future_key": {"x": 1}})
    assert error is None and frame.t == 2.0


def test_status_nested_values_must_be_finite_vectors():
    record = status_record()
    record["command"] = [0.5, float("inf"), 0.0]
    frame, _ = R.frame_from_status(record)
    assert frame.command_vel is None
    assert "command_velocity" in frame.missing


def test_controller_mode_needs_observed_state_not_policy_columns():
    # A CSV with policy columns but PASSIVE state must not claim RL.
    header = ["time", "supervisor_state", "MdlRLPolicy_infer_us",
              "supervisor_control_mode"]
    row = ["1.0", "0", "120", "0"]
    frame = R.frame_from_csv(R.CsvLayout(header), row)
    assert frame.controller is None
    assert frame.supervisor_state == "PASSIVE"

    row[1] = "4"
    row[3] = "5"
    frame = R.frame_from_csv(R.CsvLayout(header), row)
    assert frame.controller == "residual RL + WBC"
    assert frame.control_mode == "RL_LOCOMOTION"


def test_controller_labels_match_the_state_classes():
    # Derived from supervisor/SupervisorStates.hh, which says what each state
    # actually grabs: StandUpState uses MdlStandUp only, BalanceStandState
    # uses WBIC only, LocomotionState uses MPC + WBIC.  These three were
    # previously all reported as "MPC + WBIC".
    states = {"PASSIVE": None, "STAND_UP": "stand-up",
              "BALANCE_STAND": "WBIC", "LOCOMOTION": "MPC + WBIC",
              "RL_LOCOMOTION": "residual RL + WBC"}
    layout = R.CsvLayout(["time", "supervisor_state", "supervisor_control_mode"])
    for index, (name, expected) in enumerate(states.items()):
        frame = R.frame_from_csv(layout, ["1.0", str(index), "0"])
        assert frame.supervisor_state == name, name
        assert frame.controller == expected, name
        assert R.controller_path_for_state(name) == expected, name


def csv_header():
    header = ["time", "supervisor_state", "supervisor_control_mode"]
    header += [f"MdlStateEstimator_p[{i}]" for i in range(3)]
    header += [f"MdlStateEstimator_rpy[{i}]" for i in range(3)]
    header += [f"MdlStateEstimator_contact[{i}]" for i in range(4)]
    header += [f"MdlStateEstimator_vBody[{i}]" for i in range(3)]
    header += [f"MdlWBIC_wbc_body_vel_cmd[{i}]" for i in range(3)]
    header += [f"MdlUnitreeDriver_wire_tau[{i}]" for i in range(12)]
    header += [
        "MdlUnitreeDriver_estop_flags", "MdlUnitreeDriver_state_age_us",
        "MdlUnitreeDriver_lowcmd_hz", "MdlUnitreeDriver_max_gap_ms",
        "MdlUnitreeDriver_overrun_count",
        "supervisor_operator_enabled", "supervisor_operator_latched",
        "supervisor_operator_latch", "supervisor_operator_armed",
        "supervisor_operator_applied", "supervisor_operator_plant_healthy",
        "supervisor_operator_request_rejected",
        "MdlOperatorInput_enabled", "MdlOperatorInput_attached",
        "MdlOperatorInput_valid", "MdlOperatorInput_new_frame",
        "MdlOperatorInput_buttons", "MdlOperatorInput_sample_age_s",
    ]
    return header


def csv_row():
    row = ["3.0", "3", "4"]
    row += ["0.1", "0.2", "0.281"]
    row += ["0.01", "-0.02", "0.0"]
    row += ["1", "0.5", "0", "0.5"]
    row += ["0.31", "0.02", "0.0"]
    row += ["0.30", "0.01", "0.0"]
    row += [str(0.5 * i) for i in range(12)]
    row += ["8", "350", "486.0", "4.2", "3"]
    row += ["1", "1", "8", "0", "3", "1", "0"]
    row += ["1", "1", "1", "1", "257", "0.01"]
    return row


def test_csv_mapping_plant_motor_and_operator_status():
    layout = R.CsvLayout(csv_header())
    frame = R.frame_from_csv(layout, csv_row())
    assert frame.t == 3.0
    assert frame.supervisor_state == "LOCOMOTION"
    assert frame.control_mode == "LOCOMOTION"
    assert frame.controller == "MPC + WBIC"
    assert frame.plant.height == pytest.approx(0.281)
    assert frame.plant.roll == pytest.approx(0.01)
    assert frame.plant.estop_flags == 8
    assert R.estop_bit_names(frame.plant.estop_flags) == ("fall",)
    assert frame.plant.driver_fresh is True
    assert frame.plant.lowcmd_hz == pytest.approx(486.0)
    assert frame.motor.tau_source == "wire (driver)"
    assert frame.motor.tau[0] == 0.0 and frame.motor.tau[11] == 5.5
    assert frame.arbiter.enabled is True
    assert frame.arbiter.latched is True
    assert frame.arbiter.latch == "stop"
    assert frame.arbiter.armed is False
    assert frame.arbiter.mode == "LOCOMOTION"
    assert frame.operator.present is True
    assert frame.operator.fresh is True
    assert frame.operator.buttons == 257
    assert frame.operator.sample_age_s == pytest.approx(0.01)
    # This build does not export session/sequence.
    assert frame.operator.session is None
    assert frame.operator.sequence is None
    assert {"input_session", "input_sequence"} <= frame.missing
    assert frame.command_vel == (0.30, 0.01, 0.0)
    assert frame.body_vel == (0.31, 0.02, 0.0)
    assert frame.contacts == (1.0, 0.5, 0.0, 0.5)


def test_csv_missing_columns_stay_unavailable():
    layout = R.CsvLayout(["time", "supervisor_state"])
    frame = R.frame_from_csv(layout, ["1.0", "0"])
    assert frame.plant.estop_flags is None
    assert frame.plant.height is None
    assert frame.motor.tau is None
    assert frame.command_vel is None
    assert frame.body_vel is None
    assert frame.contacts is None
    assert frame.operator.present is None
    assert {"estop_flags", "height", "motor_tau", "command_velocity",
            "body_velocity", "contacts"} <= frame.missing

    # An unexported estop is unknown, never "no fault observed": the viewer
    # must not paint this green.
    assert frame.motor.faults is None


def test_csv_row_without_time_is_skipped():
    layout = R.CsvLayout(["time", "supervisor_state"])
    assert R.frame_from_csv(layout, ["", "0"]) is None


def test_driver_freshness_is_derived_only_from_state_age():
    layout = R.CsvLayout(["time", "supervisor_state",
                          "MdlUnitreeDriver_state_age_us"])
    fresh = R.frame_from_csv(layout, ["1", "3", "5000"])
    stale = R.frame_from_csv(layout, ["1", "3", "25000"])
    assert fresh.plant.driver_fresh is True
    assert stale.plant.driver_fresh is False


def test_freshness_never_green_without_recent_arrival():
    assert R.freshness(100.0, None) == "NO DATA"
    assert R.freshness(100.0, 99.5) == "LIVE"
    assert R.freshness(100.0, 95.0) == "STALE"


def test_history_filter_by_mode_faults_and_window():
    frames = [
        R.Frame(t=0.0, supervisor_state="PASSIVE"),
        R.Frame(t=1.0, supervisor_state="LOCOMOTION"),
        R.Frame(t=2.0, supervisor_state="PASSIVE",
                arbiter=R.ArbiterView(latched=True, latch="plant_fault"),
                plant=R.PlantView(estop_flags=8)),
        R.Frame(t=3.0, supervisor_state="LOCOMOTION"),
    ]
    assert [f.t for f in R.HistoryFilter().apply(frames)] == [0, 1, 2, 3]
    assert [f.t for f in R.HistoryFilter(
        modes=("LOCOMOTION",)).apply(frames)] == [1, 3]
    assert [f.t for f in R.HistoryFilter(faults_only=True).apply(frames)] == [2]
    assert [f.t for f in R.HistoryFilter(last_s=1.5).apply(frames)] == [2, 3]


def test_estop_bits_and_unknown_bits():
    assert R.estop_bit_names(0) == ()
    # Not exported is NOT clear: callers must render unknown, never healthy.
    with pytest.raises(ValueError):
        R.estop_bit_names(None)
    assert R.estop_bit_names(0x2 | 0x8) == ("operator_stop", "fall")
    # 0x4 is the driver's loop-overrun bit (EstopLatch.hh), not a remote stop.
    assert R.estop_bit_names(0x4) == ("loop_overrun",)
    # A bit outside the contract is surfaced, not silently dropped.
    assert R.estop_bit_names(0x40) == ("UNKNOWN(0x40)",)


def test_body_velocity_from_positions_is_derived():
    velocities = R.body_velocity_from_positions(
        [(0.0, 0.0, 0.1), (0.1, 0.0, 0.2), (0.2, 0.0, 0.3)],
        [0.0, 1.0, 2.0])
    assert velocities[1] == pytest.approx((0.1, 0.0, 0.1))
    assert velocities[0] == pytest.approx((0.1, 0.0, 0.1))


def test_source_reports_missing_file_as_error(tmp_path: Path):
    source = CsvTelemetrySource(str(tmp_path / "absent.csv"))
    result = source.poll(now=1.0)
    assert result.frames == []
    assert source.health.ok is False
    assert "absent.csv" in source.health.error
    source.close()


def test_source_reads_csv_without_writing(tmp_path: Path):
    path = tmp_path / "logs.csv"
    path.write_text(",".join(csv_header()) + "\n" + ",".join(csv_row()) + "\n")
    before = path.read_bytes()
    source = CsvTelemetrySource(str(path))
    result = source.poll(now=1.0)
    assert len(result.frames) == 1
    assert source.health.ok is True
    assert path.read_bytes() == before
    source.close()


def test_gui_and_sources_have_no_command_or_network_imports():
    """The GUI and its readers must stay observation-only."""
    import inspect

    from evaluation.hardware.observer import app, records, sources, x11

    code = "\n".join(inspect.getsource(module) for module in
                     (app, records, sources, x11))
    for forbidden in ("import socket", "import subprocess", "shm_open",
                      "/dev/input", "import requests", "import urllib"):
        assert forbidden not in code


def test_probe_replay_maps_height_and_marks_contact_missing(tmp_path: Path):
    from evaluation.hardware.observer import demo

    log = tmp_path / "stage5_probe.log"
    log.write_text(
        "[probe] mode=lowstate seconds=3.0 domain=1 iface=lo\n"
        "[probe lowstate] rate= 800.0 Hz tick=800 q=[1.000 0.000 0.000 0.000]"
        " FR_knee_q= -2.0 pos=[0.000 0.000 0.300]\n"
        "[probe lowstate] rate= 800.0 Hz tick=1600 q=[1.000 0.000 0.000 0.000]"
        " FR_knee_q= -1.9 pos=[0.100 0.000 0.320]\n"
        "[probe lowstate] rate= 800.0 Hz tick=2400 q=[1.000 0.000 0.000 0.000]"
        " FR_knee_q= -1.8 pos=[0.200 0.000 0.340]\n")
    frames = demo.load_probe(str(log))
    assert [round(f.t, 2) for f in frames] == [1.0, 2.0, 3.0]
    assert frames[1].plant.height == pytest.approx(0.320)
    assert frames[1].body_vel == pytest.approx((0.1, 0.0, 0.02))
    assert frames[0].demo is True
    assert "contact" in frames[0].missing
    assert frames[0].controller is None
