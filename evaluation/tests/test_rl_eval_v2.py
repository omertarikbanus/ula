"""Unit tests for QuadrupedWBC-v2 manifest loading in evaluation/core/_rl_eval.py."""
import json
import types

import pytest

from evaluation.core import _rl_eval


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
