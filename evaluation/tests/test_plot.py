from evaluation import plot


def test_main_auto_detects_present_controllers_and_uses_run_directory(
        monkeypatch, tmp_path):
    cells = {("fwd", 2.0)}
    monkeypatch.setattr(
        plot,
        "discover",
        lambda test, tag: cells if tag in {"wbic", "rl_ours"} else set(),
    )

    seen = {}

    def fake_load_all(test, tag_map):
        seen["test"] = test
        seen["tags"] = list(tag_map)
        return ({label: {("fwd", 2.0): 1.0} for label in tag_map.values()},
                ["fwd"], [2.0])

    monkeypatch.setattr(plot, "load_all", fake_load_all)
    monkeypatch.setattr(plot, "ANALYSIS_DIR", str(tmp_path))

    outputs = []
    monkeypatch.setattr(plot, "fig_curves", lambda data, dirs, mags, out: outputs.append(out))
    monkeypatch.setattr(plot, "fig_heatmap", lambda test, tag_map, dirs, mags, out: outputs.append(out))
    monkeypatch.setattr(plot, "fig_overall", lambda data, dirs, mags, out: outputs.append(out))

    assert plot.main(["--test", "alpha_fast"]) == 0
    assert seen == {"test": "alpha_fast", "tags": ["wbic", "rl_ours"]}
    assert outputs == [
        str(tmp_path / "alpha_fast" / "fig3_survival_curves.pdf"),
        str(tmp_path / "alpha_fast" / "fig3_survival_heatmap.pdf"),
        str(tmp_path / "alpha_fast" / "fig3_survival_overall.pdf"),
    ]


def test_main_fails_when_run_has_no_directional_results(monkeypatch, capsys):
    monkeypatch.setattr(plot, "discover", lambda test, tag: set())

    assert plot.main(["--test", "empty_run"]) == 1
    assert "no directional controller results" in capsys.readouterr().out


def test_load_all_excludes_partially_completed_magnitude(monkeypatch):
    complete = {(direction, 68.0) for direction in plot.DIR_ORDER}
    cells = {
        "wbic": complete | {(direction, 72.0) for direction in plot.DIR_ORDER},
        "rl_ours": complete | {("fwd", 72.0)},
    }
    monkeypatch.setattr(plot, "discover", lambda test, tag: cells[tag])
    monkeypatch.setattr(plot.R, "survival_rate", lambda path: 1.0)

    _, dirs, mags = plot.load_all(
        "stopped_run",
        {"wbic": plot.LABELS["kim"], "rl_ours": plot.LABELS["ours"]},
    )

    assert dirs == plot.DIR_ORDER
    assert mags == [68.0]
