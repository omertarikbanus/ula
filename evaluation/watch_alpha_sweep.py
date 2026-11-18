#!/usr/bin/env python3
"""Continue the Alpha/WBIC sweep in 4 N·s steps until both are 0% everywhere."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
from core import results as R  # noqa: E402

RUN = "20260805_alpha_vs_wbic_fast"
RESULTS = R.RESULTS_DIR / RUN
STATUS = RESULTS / "adaptive_sweep_status.json"
LOG = R.RESULTS_DIR / f"{RUN}.adaptive_until_zero.console.log"
WAIT_PID = 1812136
CONTROLLERS = ("wbic", "rl_X")
DIRS = ("fwd", "back", "left", "right", "up", "down")
INITIAL_IMPULSES = (20, 28, 32, 36)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _write_status(**fields) -> None:
    payload = {"updated_utc": _now(), **fields}
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, STATUS)


def _evaluation_alive(pid: int) -> bool:
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return False
    return b"evaluation/run.py" in command and b"20,28,32,36" in command


def _cell_path(tag: str, direction: str, impulse: int) -> Path:
    return RESULTS / tag / f"{direction}_{impulse:02d}Ns" / "summary.csv"


def _survivors(impulse: int) -> dict[str, dict[str, int]] | None:
    result: dict[str, dict[str, int]] = {}
    for tag in CONTROLLERS:
        result[tag] = {}
        for direction in DIRS:
            path = _cell_path(tag, direction, impulse)
            try:
                with path.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
            except OSError:
                return None
            if len(rows) != 6 or any("survived" not in row for row in rows):
                return None
            result[tag][direction] = sum(int(row["survived"]) for row in rows)
    return result


def _run(command: list[str]) -> int:
    with LOG.open("a") as stream:
        stream.write(f"\n[{_now()}] $ {' '.join(command)}\n")
        stream.flush()
        return subprocess.run(
            command,
            cwd=EVAL_DIR,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def main() -> int:
    _write_status(state="waiting_for_initial_batch", wait_pid=WAIT_PID)
    while _evaluation_alive(WAIT_PID):
        time.sleep(15)

    missing = [j for j in INITIAL_IMPULSES if _survivors(j) is None]
    if missing:
        _write_status(state="failed", reason="initial_batch_incomplete",
                      missing_impulses=missing)
        return 2

    impulse = 40
    while True:
        _write_status(state="running", impulse_Ns=impulse)
        command = [
            "python3", "run.py", "modest",
            "--controllers", "kim,ours",
            "--impulses", str(impulse),
            "--runs", "6",
            "--trace-runs", "1",
            "--run-dir", RUN,
            "--rl-model-ours", "/app/data/alpha/quadruped_ppo_model.zip",
            "--no-noforce",
            "--skip-existing",
        ]
        returncode = _run(command)
        survivors = _survivors(impulse)
        if survivors is None:
            _write_status(state="failed", reason="batch_incomplete",
                          impulse_Ns=impulse, evaluation_returncode=returncode)
            return 2

        all_zero = all(
            count == 0
            for controller in survivors.values()
            for count in controller.values()
        )
        _write_status(state="batch_complete", impulse_Ns=impulse,
                      survivors_out_of_6=survivors,
                      evaluation_returncode=returncode,
                      stop_condition_met=all_zero)
        if all_zero:
            plot_returncode = _run([
                "python3", "run.py", "plot", "--run", RUN,
            ])
            _write_status(state="complete", terminal_impulse_Ns=impulse,
                          survivors_out_of_6=survivors,
                          plot_returncode=plot_returncode)
            return 0 if plot_returncode == 0 else 3
        impulse += 4


if __name__ == "__main__":
    raise SystemExit(main())
