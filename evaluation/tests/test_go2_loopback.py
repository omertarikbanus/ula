"""Loopback stage tests (Stage 6 / regression) for the Go2 pipeline.

Everything here is skipped unless GO2_LOOPBACK=1: the tests drive the real
unitree_mujoco simulator and the go2 executables, which takes minutes and
needs a display. Stage 0 (static) checks live in
test_go2_hardware_config.py and always run.
"""

import os
import re
import shutil
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNNER = os.path.join(REPO, "evaluation", "hardware", "run_loopback.py")

pytestmark = pytest.mark.skipif(
    os.environ.get("GO2_LOOPBACK") != "1",
    reason="set GO2_LOOPBACK=1 to run the loopback stages (needs the "
           "unitree_mujoco simulator, a display, and the go2 binaries)")


def _run_stage(stage):
    if not shutil.which("Xvfb") and not os.environ.get("DISPLAY"):
        pytest.skip("no display available")
    r = subprocess.run([sys.executable, RUNNER, "--stage", stage],
                       capture_output=True, text=True, timeout=600)
    return r


def test_stage1_topic_smoke():
    r = _run_stage("1")
    assert "PASS" in r.stdout, r.stdout + r.stderr


def test_stage2_sign_and_saturation():
    r = _run_stage("2")
    assert "stage2_signs" in r.stdout and "FAIL" not in r.stdout, \
        r.stdout + r.stderr


def test_stage3_low_level_stand():
    r = _run_stage("3")
    assert "stage3" in r.stdout and "FAIL" not in r.stdout, r.stdout + r.stderr


def test_stage7_safety_gates():
    r = _run_stage("7")
    assert "stage7" in r.stdout and "FAIL" not in r.stdout, r.stdout + r.stderr


def test_stage5_rl_rollout():
    policy = os.path.join(REPO, "src", "controller", "data", "policies",
                          "rudin_v1_seed1", "policy.pt")
    if not os.path.exists(policy):
        pytest.skip("no exported policy; run tools/export_deploy_policy.py")
    r = _run_stage("5")
    assert "stage5" in r.stdout and "FAIL" not in r.stdout, r.stdout + r.stderr
