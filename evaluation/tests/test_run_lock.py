from pathlib import Path

import pytest

from evaluation import run as evaluation_run
from evaluation.core.controllers import resolve_controllers
from simulator_lock import DEFAULT_SIMULATOR_LOCK, LockBusyError, SimulatorLock


class _RecordingLock:
    events = None

    def __init__(self, path=DEFAULT_SIMULATOR_LOCK, *, purpose, command):
        assert Path(path) == DEFAULT_SIMULATOR_LOCK
        self.purpose = purpose
        self.command = tuple(command)

    def __enter__(self):
        self.events.append(("enter", self.purpose, self.command))
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.events.append(("exit", exc_type))


@pytest.mark.parametrize("command", ["sweep", "probe", "ablation", "inspect"])
def test_simulator_commands_hold_one_outer_shared_lock(command, monkeypatch):
    events = []
    _RecordingLock.events = events
    monkeypatch.setattr(evaluation_run, "SimulatorLock", _RecordingLock)
    monkeypatch.setattr(
        evaluation_run,
        "_dispatch",
        lambda args: events.append(("dispatch", args.test)),
    )

    argv = [command]
    if command == "inspect":
        argv += ["--param", "on_duration", "--range", "0.1,0.2,2"]
    evaluation_run.main(argv)

    assert [event[0] for event in events] == ["enter", "dispatch", "exit"]
    assert events[0][1] == f"final evaluation: {command}"
    assert events[0][2] == ("run.py", *argv)


def test_inspect_defaults_to_a_registered_controller(monkeypatch):
    dispatched = []
    monkeypatch.setattr(evaluation_run, "SimulatorLock", _RecordingLock)
    monkeypatch.setattr(_RecordingLock, "events", [])
    monkeypatch.setattr(evaluation_run, "_dispatch", dispatched.append)

    evaluation_run.main(["inspect", "--param", "on_duration", "--range", "0.1,0.2,2"])

    assert [c.key for c in resolve_controllers(dispatched[0].controller)] == ["ours"]


def test_plot_does_not_acquire_simulator_lock(monkeypatch):
    monkeypatch.setattr(
        evaluation_run,
        "SimulatorLock",
        lambda *args, **kwargs: pytest.fail("plot must not acquire simulator lock"),
    )
    dispatched = []
    monkeypatch.setattr(
        evaluation_run,
        "_dispatch",
        lambda args: dispatched.append(args.test),
    )

    evaluation_run.main(["plot"])

    assert dispatched == ["plot"]


def test_evaluation_uses_shared_lock_and_canonical_path():
    assert evaluation_run.SimulatorLock is SimulatorLock
    assert DEFAULT_SIMULATOR_LOCK == (
        Path(__file__).resolve().parents[2] / "src" / "controller" / "data" / "current" / ".simulator.lock"
    )


def test_busy_lock_fails_before_dispatch(monkeypatch, capsys):
    class _BusyLock:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise LockBusyError("simulator lock busy: unit-test owner")

        def __exit__(self, exc_type, exc, traceback):
            return None

    monkeypatch.setattr(evaluation_run, "SimulatorLock", _BusyLock)
    monkeypatch.setattr(
        evaluation_run,
        "_dispatch",
        lambda args: pytest.fail("busy lock must fail before evaluation dispatch"),
    )

    with pytest.raises(SystemExit, match="2"):
        evaluation_run.main(["probe"])

    assert "simulator lock busy: unit-test owner" in capsys.readouterr().err
