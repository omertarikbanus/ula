"""Unit tests for evaluation/core/_rl_eval.py."""
import base64
import csv
import json
import sys
import types

import numpy as np
import pytest

from evaluation.core import _rl_eval
from evaluation.core import initstate as I
from evaluation.core import metrics as M
from evaluation.core.forces import ForceSpec


def _write_manifest(directory, payload):
    path = directory / "quadruped_ppo_model_manifest.json"
    path.write_text(json.dumps(payload))
    return path


def test_obs_dim_93_maps_to_v2():
    assert _rl_eval.OBS_DIM_TO_ENV[93] == "QuadrupedWBC-v2"
    assert _rl_eval._env_name_for_obs_dim(93) == "QuadrupedWBC-v2"


def test_v2_env_settings_reads_manifest_beside_any_checkpoint(tmp_path):
    for settings in ({"obs_blocks": "", "contact_flags": "schedule"},
                     {"obs_blocks": "est_foot,est_body", "contact_flags": "estimate"}):
        _write_manifest(tmp_path, {"args": settings})
        for name in ("quadruped_ppo_model.zip", "quadruped_ppo_model_ckpt_1000000.zip"):
            assert _rl_eval._v2_env_settings(tmp_path / name) == settings


def test_v2_env_settings_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="quadruped_ppo_model_manifest.json"):
        _rl_eval._v2_env_settings(tmp_path / "quadruped_ppo_model.zip")


@pytest.mark.parametrize("payload", [
    {},
    [],
    {"args": "not-a-dict"},
    {"args": {"contact_flags": "schedule"}},
    {"args": {"obs_blocks": ""}},
    {"args": {"obs_blocks": "", "contact_flags": ""}},
    {"args": {"obs_blocks": None, "contact_flags": "schedule"}},
    {"args": {"obs_blocks": "", "contact_flags": 123}},
])
def test_v2_env_settings_missing_or_invalid_setting_raises(tmp_path, payload):
    _write_manifest(tmp_path, payload)
    with pytest.raises(ValueError):
        _rl_eval._v2_env_settings(tmp_path / "quadruped_ppo_model.zip")


def test_make_env_passes_v2_settings_and_skips_manifest_for_v0(tmp_path, monkeypatch):
    seen = []

    def fake_setup(env_name, num_envs, seed, env_config):
        seen.append((env_name, dict(env_config)))
        dim = 93 if env_name == "QuadrupedWBC-v2" else 54
        return types.SimpleNamespace(observation_space=types.SimpleNamespace(shape=(dim,)))

    monkeypatch.setattr(_rl_eval, "setup_environment", fake_setup)
    monkeypatch.setattr(_rl_eval, "load_model_and_normalization", lambda **kw: ("model", kw["env"]))

    # v0 needs no manifest.
    monkeypatch.setattr(_rl_eval, "checkpoint_obs_dim", lambda m, v: 54)
    _rl_eval._make_env("cfg.toml", "", 0, str(tmp_path / "m.zip"), None)
    assert seen[-1][0] == "QuadrupedWBC-v0"
    assert "obs_blocks" not in seen[-1][1]
    assert "contact_flags" not in seen[-1][1]

    # v2 reads and forwards manifest settings.
    _write_manifest(tmp_path, {"args": {"obs_blocks": "est_foot", "contact_flags": "estimate"}})
    monkeypatch.setattr(_rl_eval, "checkpoint_obs_dim", lambda m, v: 93)
    _rl_eval._make_env("cfg.toml", "", 0, str(tmp_path / "m.zip"), None)
    assert seen[-1][0] == "QuadrupedWBC-v2"
    assert seen[-1][1]["obs_blocks"] == "est_foot"
    assert seen[-1][1]["contact_flags"] == "estimate"


class _PooledEnv:
    """Two episodes with onset at 0.5 s; env 0 falls 0.1 s later, env 1 never."""

    def reset(self):
        self.step_count = 0
        return np.zeros((2, 1))

    def step(self, action):
        self.step_count += 1
        t = 0.01 * self.step_count
        infos = [{"sim_time": t, "force_onset": 0.5, "force_applied": np.zeros(3),
                  "body_height": 0.3, "x_velocity": 0.5,
                  "fall": float(i == 0 and t >= 0.6)} for i in range(2)]
        return np.zeros((2, 1)), np.zeros(2), np.zeros(2, dtype=bool), infos

    def close(self):
        pass


def test_pooled_survival_time_stops_at_the_first_fall(tmp_path, monkeypatch):
    model = types.SimpleNamespace(predict=lambda obs, deterministic: (np.zeros((2, 1)), None))
    monkeypatch.setattr(_rl_eval, "_make_env", lambda *a, **kw: (model, _PooledEnv()))
    monkeypatch.setattr(_rl_eval.time, "sleep", lambda s: None)
    args = types.SimpleNamespace(runs=2, seed=0, nominal_speed=0.5, randomize_init=False,
                                 action_ablation="none", episode_offset=0)
    summary = tmp_path / "summary.csv"
    sf = open(summary, "w", newline="")
    sw = csv.DictWriter(sf, fieldnames=_rl_eval.SUMMARY_COLS, extrasaction="ignore")
    sw.writeheader()

    _rl_eval._run_vectorised(args, "[simulation]\n", "m.zip", None, sw, sf, tmp_path)

    with open(summary, newline="") as f:
        fallen, survivor = list(csv.DictReader(f))
    assert fallen["survived"] == "0"
    assert float(fallen["survival_time"]) == pytest.approx(0.1)
    assert survivor["survived"] == "1"
    assert float(survivor["survival_time"]) == pytest.approx(M.T_EVAL)


def test_rsl_env_is_commanded_at_the_requested_speed(monkeypatch):
    seen = {}
    monkeypatch.setitem(sys.modules, "envpool", types.SimpleNamespace(
        make=lambda task, **kw: seen.update(kw)))
    _rl_eval._RslVecEnv("cfg.toml", "", 0, 1, 0.5)
    assert seen["pd_command_vx"] == 0.5


def test_a_joint_pd_checkpoint_gives_every_journal_metric(tmp_path, monkeypatch):
    """One traced episode of a .pt policy whose weights are all zero: it stands."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ula_envs")
    monkeypatch.syspath_prepend("/app/third-party/rsl_rl")
    modules = pytest.importorskip("rsl_rl.modules")
    policy = modules.ActorCritic(48, 48, 12, **_rl_eval.RSL_POLICY_CFG)
    state = {name: torch.zeros_like(w) for name, w in policy.state_dict().items()}
    torch.save({"model_state_dict": state}, tmp_path / "model.pt")
    stub = ForceSpec(disturbance="velocity", direction="left", push_velocity=0.5).to_rl_stub(
        base_config="envpool_train_rudin.toml")
    monkeypatch.setattr(sys, "argv", [
        "_rl_eval.py", "--stub-b64", base64.b64encode(stub.encode()).decode(),
        "--runs", "1", "--model", str(tmp_path / "model.pt"), "--out", str(tmp_path)])
    _rl_eval.main()

    with open(tmp_path / "summary.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert M.nonfinite_required_journal_metrics(row) == []
    # The log holds the policy's own command: this robot's speed, not the nominal
    # one, and the yaw rate that corrects its heading.
    trace = M.load_rows(tmp_path / "trace_run01.csv")[-100:]
    speed, yaw_rate = ({float(r[M.COL_CMD_VEL_PD.format(i)]) for r in trace} for i in (0, 2))
    assert len(speed) == 1 and 0 < abs(speed.pop() - I.NOMINAL_SPEED) <= I.SPEED
    assert len(yaw_rate) > 1
