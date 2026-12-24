import csv

from evaluation import journal_plots as JP
from evaluation.core import metrics as M


def _long_row(controller, metric, mean, condition="noforce", cell="noforce",
              direction="noforce", impulse="", n=25, lo=None, hi=None):
    return {
        "controller": controller, "cell": cell, "condition": condition,
        "direction": direction, "impulse_Ns": impulse, "metric": metric,
        "n": str(n), "mean": "" if mean is None else str(mean),
        "sd": "0.0", "median": "" if mean is None else str(mean),
        "ci95_lo": "" if lo is None else str(lo),
        "ci95_hi": "" if hi is None else str(hi),
    }


def test_stat_returns_none_when_metric_missing_or_all_nan():
    rows = [_long_row("wbic", "torque_rms_Nm", None)]
    assert JP.stat(rows, "wbic", "torque_rms_Nm") is None
    assert JP.stat(rows, "wbic", "some_other_metric") is None


def test_stat_returns_mean_and_ci_when_present():
    rows = [_long_row("wbic", "torque_rms_Nm", 12.5, lo=11.0, hi=14.0)]
    result = JP.stat(rows, "wbic", "torque_rms_Nm")
    assert result == {"mean": 12.5, "lo": 11.0, "hi": 14.0, "n": "25"}


def test_mean_across_cells_averages_every_matching_disturbance_cell():
    rows = [
        _long_row("wbic", "recovery_energy_excess_abs_J", 10.0,
                 condition="disturbance", cell="fwd_08Ns", direction="fwd", impulse="8.0"),
        _long_row("wbic", "recovery_energy_excess_abs_J", 30.0,
                 condition="disturbance", cell="fwd_16Ns", direction="fwd", impulse="16.0"),
        # A different metric/controller must not leak into the average.
        _long_row("wbic", "recovery_energy_excess_positive_J", 999.0,
                 condition="disturbance", cell="fwd_08Ns", direction="fwd", impulse="8.0"),
        _long_row("rl_ours", "recovery_energy_excess_abs_J", 500.0,
                 condition="disturbance", cell="fwd_08Ns", direction="fwd", impulse="8.0"),
    ]

    result = JP.mean_across_cells(rows, "wbic", "recovery_energy_excess_abs_J",
                                  condition="disturbance")

    assert result["mean"] == 20.0  # (10 + 30) / 2, not the first row's 10.0
    assert result["n"] == 2


def test_mean_across_cells_returns_none_when_nothing_matches():
    assert JP.mean_across_cells([], "wbic", "torque_rms_Nm") is None


def test_fig_tracking_skips_and_writes_nothing_when_all_nan(tmp_path, capsys):
    rows = [_long_row("wbic", "tracking_pos_rmse_x_m", None),
            _long_row("rl_ours", "tracking_pos_rmse_x_m", None)]

    wrote = JP.fig_tracking(rows, ["wbic", "rl_ours"], tmp_path / "fig")

    assert wrote is False
    assert list(tmp_path.glob("*")) == []
    assert "skipping fig_tracking" in capsys.readouterr().out


def test_fig_tracking_writes_real_files_with_usable_data(tmp_path):
    rows = []
    for axis in ("x", "y", "z"):
        rows.append(_long_row("wbic", f"tracking_pos_rmse_{axis}_m", 0.05, lo=0.04, hi=0.06))
        rows.append(_long_row("rl_ours", f"tracking_pos_rmse_{axis}_m", 0.07, lo=0.06, hi=0.08))
    for axis in ("roll", "pitch", "yaw"):
        rows.append(_long_row("wbic", f"tracking_rpy_rmse_{axis}_rad", 0.02))
        rows.append(_long_row("rl_ours", f"tracking_rpy_rmse_{axis}_rad", 0.03))

    wrote = JP.fig_tracking(rows, ["wbic", "rl_ours"], tmp_path / "fig")

    assert wrote is True
    assert (tmp_path / "fig.pdf").is_file()
    assert (tmp_path / "fig.png").is_file()


def test_fig_effort_skips_when_no_torque_or_power_data(tmp_path, capsys):
    wrote = JP.fig_effort([], ["wbic", "rl_ours"], tmp_path / "fig")
    assert wrote is False
    assert list(tmp_path.glob("*")) == []
    assert "skipping fig_effort" in capsys.readouterr().out


def test_fig_recovery_traces_skips_when_no_archived_trace(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(JP.R, "RESULTS_DIR", tmp_path)

    wrote = JP.fig_recovery_traces("no_such_run", ["wbic"], "fwd",
                                   [("Low", 8.0)], tmp_path / "fig")

    assert wrote is False
    assert list(tmp_path.glob("fig.*")) == []
    assert "skipping fig_recovery_traces" in capsys.readouterr().out


def test_fig_recovery_traces_reads_real_archived_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(JP.R, "RESULTS_DIR", tmp_path)
    cell_dir = tmp_path / "run1" / "wbic" / "fwd_08Ns"
    cell_dir.mkdir(parents=True)
    fields = [M.SIM_TIME_COL, M.ONSET_COLUMN, M.COL_Z,
             "MdlStateEstimator_rpy[0]", "MdlStateEstimator_rpy[1]",
             "MdlConvexMPC_mpc_body_pos_cmd[2]",
             "MdlConvexMPC_mpc_body_rpy_cmd[0]", "MdlConvexMPC_mpc_body_rpy_cmd[1]"]
    with open(cell_dir / "trace_run01.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i in range(20):
            t = i * 0.1
            w.writerow({
                M.SIM_TIME_COL: t, M.ONSET_COLUMN: 1.0, M.COL_Z: 0.3 + 0.01 * i,
                "MdlStateEstimator_rpy[0]": 0.0, "MdlStateEstimator_rpy[1]": 0.0,
                "MdlConvexMPC_mpc_body_pos_cmd[2]": 0.3,
                "MdlConvexMPC_mpc_body_rpy_cmd[0]": 0.0,
                "MdlConvexMPC_mpc_body_rpy_cmd[1]": 0.0,
            })

    wrote = JP.fig_recovery_traces("run1", ["wbic"], "fwd", [("Low", 8.0)],
                                   tmp_path / "out" / "fig")

    assert wrote is True
    assert (tmp_path / "out" / "fig.pdf").is_file()


def test_fig_recovery_traces_aligns_to_the_latched_onset(tmp_path, monkeypatch):
    """The onset column reads 0 until the push latches it, so row 0 is not the onset."""
    rows = []
    for i in range(101):
        t = 0.1 * i
        latched = t >= 7.45
        rows.append({M.SIM_TIME_COL: t, M.ONSET_COLUMN: 7.5 if latched else 0.0,
                     M.COL_Z: 0.2 if latched else 0.3,
                     "MdlStateEstimator_rpy[0]": 0.0, "MdlStateEstimator_rpy[1]": 0.0})
    figures = []
    monkeypatch.setattr(JP, "_load_trace", lambda *a: rows)
    monkeypatch.setattr(JP.S, "savefig", lambda fig, out: figures.append(fig))

    JP.fig_recovery_traces("run1", ["wbic"], "fwd", [("Low", 8.0)], tmp_path / "fig")

    t_rel, height = figures[0].axes[0].lines[0].get_data()
    assert t_rel.min() < 0.0
    assert set(height[t_rel < -0.01]) == {0.3}
    assert set(height[t_rel > 0.01]) == {0.2}


def test_parse_tiers_supports_label_override_and_default():
    assert JP._parse_tiers(["8:Low", "16"]) == [("Low", 8.0), ("16 N·s", 16.0)]
