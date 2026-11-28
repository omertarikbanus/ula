#!/usr/bin/env python3
"""Focused tests for tools/export_deploy_policy.py.

Run in the envpool container from the repository root:

  PYTHONPATH=/app/src/training:/app/evaluation \
    python3 -m pytest src/controller/tools/tests -q

The residual_wbc tests build a tiny SB3 checkpoint + VecNormalize fixture, so
they do not need a training run. The real-checkpoint test is skipped when the
gitignored evaluation checkpoint is absent.
"""

import importlib.util
import json
import pickle
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

TOOL = Path(__file__).resolve().parents[1] / "export_deploy_policy.py"
# Make `import export_deploy_policy` work without a package __init__.
import sys

if str(TOOL.parent) not in sys.path:
    sys.path.insert(0, str(TOOL.parent))
E = importlib.import_module("export_deploy_policy")

REAL_CHECKPOINT = Path("/app/data/val_eps_s0_5m/quadruped_ppo_model.zip")


# --- fixtures ---------------------------------------------------------------


def _import_sb3():
    sb3 = pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import (DummyVecEnv, VecMonitor,
                                                  VecNormalize)
    import gymnasium as gym
    from gymnasium import spaces
    return sb3, PPO, DummyVecEnv, VecMonitor, VecNormalize, gym, spaces


class _ProbeEnv:
    """A Gym env that records the actions that reach env.step."""

    def __new__(cls, obs_dim, action_dim, spaces, gym):
        class Probe(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self):
                self.observation_space = spaces.Box(
                    -float("inf"), float("inf"), (obs_dim,), dtype="float32")
                self.action_space = spaces.Box(
                    -1.0, 1.0, (action_dim,), dtype="float32")
                self.actions = []

            def reset(self, *, seed=None, options=None):
                return (torch.zeros(obs_dim).numpy().astype("float32"), {})

            def step(self, action):
                self.actions.append(torch.as_tensor(action).clone().numpy())
                return (torch.zeros(obs_dim).numpy().astype("float32"),
                        0.0, False, False, {})

        return Probe()


def _make_sb3_fixture(tmp_path, obs_dim=54, action_dim=25, saturate=True):
    (sb3, PPO, DummyVecEnv, VecMonitor, VecNormalize, gym,
     spaces) = _import_sb3()
    import numpy as np

    venv = DummyVecEnv([lambda: _ProbeEnv(obs_dim, action_dim, spaces, gym)])
    model = PPO(
        "MlpPolicy", venv, n_steps=8, batch_size=8, n_epochs=1,
        policy_kwargs=dict(net_arch=[16], activation_fn=nn.Tanh),
        device="cpu", seed=0,
    )
    if saturate:
        # Guarantee two channels are outside [-1, 1] for every input, so the
        # env-action fixture cannot pass by exporting the raw mean.
        with torch.no_grad():
            model.policy.action_net.weight.normal_(0.0, 0.5)
            model.policy.action_net.bias.zero_()
            model.policy.action_net.bias[0] = 5.0
            model.policy.action_net.bias[1] = -5.0

    ckpt = tmp_path / "model.zip"
    model.save(str(tmp_path / "model"))

    rng = np.random.default_rng(7)
    vec = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
    vec.obs_rms.mean = rng.normal(0.0, 1.0, obs_dim)
    vec.obs_rms.var = rng.uniform(0.5, 2.0, obs_dim)
    vec.training = False
    vn_path = tmp_path / "model_vecnormalize.pkl"
    vec.save(str(vn_path))
    return model, vec, venv, ckpt, vn_path


def _run_export(monkeypatch, ckpt, out_dir, line="residual_wbc", vn=None,
                sys_path=None):
    argv = ["export_deploy_policy.py", "--checkpoint", str(ckpt),
            "--line", line, "--output", str(out_dir)]
    if vn is not None:
        argv += ["--vecnormalize", str(vn)]
    if sys_path is not None:
        argv += ["--sys-path", str(sys_path)]
    monkeypatch.setattr(sys, "argv", argv)
    return E.main()


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    import numpy as np
    pytest.importorskip("stable_baselines3")
    tmp = tmp_path_factory.mktemp("residual_fixture")
    model, vec, venv, ckpt, vn_path = _make_sb3_fixture(tmp)
    out = tmp / "export"
    # Direct call (no monkeypatch needed at module scope).
    old = sys.argv
    try:
        sys.argv = ["export_deploy_policy.py", "--checkpoint", str(ckpt),
                    "--line", "residual_wbc", "--vecnormalize", str(vn_path),
                    "--output", str(out)]
        assert E.main() is None
    finally:
        sys.argv = old
    manifest = json.loads((out / "policy_manifest.json").read_text())
    scripted = torch.jit.load(str(out / "policy.pt"))
    with open(vn_path, "rb") as f:
        vec_loaded = pickle.load(f)
    np = np
    return dict(model=model, vec=vec_loaded, venv=venv, ckpt=ckpt,
                vn_path=vn_path, out=out, manifest=manifest,
                scripted=scripted, np=np, tmp=tmp)


def _fixtures(vec, np):
    mean = np.asarray(vec.obs_rms.mean, dtype=np.float64)
    std = np.sqrt(np.asarray(vec.obs_rms.var, dtype=np.float64) + vec.epsilon)
    rng = np.random.default_rng(11)
    raw = np.concatenate([
        mean + rng.normal(size=(64, 54)) * std,
        mean + rng.normal(size=(16, 54)) * std * 50.0,
        mean + np.sign(rng.normal(size=(8, 54))) * std * 100.0,
    ]).astype(np.float32)
    normalized = vec.normalize_obs(raw)
    return raw, normalized


# --- residual_wbc: valid export and parity ---------------------------------


def test_residual_wbc_export_manifest_contract(synthetic):
    m = synthetic["manifest"]
    assert m["manifest_version"] == 2
    assert m["line"] == "residual_wbc"
    assert (m["obs_dim"], m["action_dim"]) == (54, 25)
    assert (m["policy_dt"], m["decimation"], m["controller_dt"]) == (
        0.01, 5, 0.002)
    contract = m["export_contract"]
    assert contract["input"]["shape"] == [54]
    assert contract["input"]["privileged_dims"] == 0
    assert contract["output"]["shape"] == [25]
    assert contract["output"]["bounds"] == [-1.0, 1.0]
    assert contract["output"]["raw_mean_exported"] is False
    assert "env.step" in contract["output"]["contract"]
    assert m["normalization"]["folded_into_module"] is True
    assert m["normalization"]["order"] == "normalize -> clip_obs -> actor MLP"
    assert len(m["normalization"]["obs_rms_mean"]) == 54
    assert m["excluded_privileged_observations"]["source_indices"] == [54, 60]
    assert len(m["action_decode"]["per_channel"]) == 25
    assert m["timing"]["policy_rate_hz"] == 100.0
    assert m["timing"]["control_rate_hz"] == 500.0


def test_residual_wbc_matches_env_input(synthetic):
    """The exported output must equal the action the eval path passes to env."""
    np = synthetic["np"]
    raw, normalized = _fixtures(synthetic["vec"], np)
    model = synthetic["model"]
    scripted = synthetic["scripted"]

    env_action, _ = model.predict(normalized, deterministic=True)
    env_action = np.asarray(env_action, dtype=np.float32)
    with torch.no_grad():
        exported = scripted(torch.from_numpy(raw)).numpy()

    np.testing.assert_allclose(exported, env_action, atol=2e-5, rtol=0)

    # The output TYPE is part of the contract, and assert_allclose ignores it:
    # a double tensor would pass every numeric check above and then fail on
    # the robot, where the loader requests a float pointer and falls back to
    # repeating its last action.  Pin the exported dtype explicitly.
    assert exported.dtype == np.float32, (
        f"exported action is {exported.dtype}, the robot expects float32")
    # The robot passes ONE observation: the deployed contract is 1-D [54] in,
    # 1-D [25] out.  (The batch above is only the test's convenience.)
    single = torch.from_numpy(raw[0].copy())
    with torch.no_grad():
        out = scripted(single)
    assert out.dtype == torch.float32, (
        f"module returns {out.dtype}, the robot requests a float32 buffer")
    assert out.dim() == 1 and out.shape[0] == 25, (
        f"single-observation output is {tuple(out.shape)}, expected (25,)")


def test_residual_wbc_saturated_fixture_uses_env_action(synthetic):
    """A saturated fixture must follow the clipped contract, not the raw mean."""
    np = synthetic["np"]
    raw, normalized = _fixtures(synthetic["vec"], np)
    model = synthetic["model"]
    scripted = synthetic["scripted"]
    low = np.asarray(model.action_space.low, dtype=np.float64)
    high = np.asarray(model.action_space.high, dtype=np.float64)

    raw_mean = E._raw_mean(model, normalized, np)
    with torch.no_grad():
        exported = scripted(torch.from_numpy(raw)).numpy()

    saturated = (raw_mean < low - 1e-6) | (raw_mean > high + 1e-6)
    assert np.count_nonzero(saturated) > 0, "fixture must saturate"
    # The exported value is the clipped mean...
    np.testing.assert_allclose(
        exported[saturated], np.clip(raw_mean, low, high)[saturated],
        atol=2e-5, rtol=0)
    # ...and demonstrably NOT the raw mean.
    assert np.max(np.abs(exported[saturated] - raw_mean[saturated])) > 1.0
    # Unclipped channels still carry the exact mean.
    inside = ~saturated
    np.testing.assert_allclose(
        exported[inside], raw_mean[inside], atol=2e-5, rtol=0)


def test_residual_wbc_env_step_receives_exported_action(synthetic):
    """Literal check: record what env.step() receives in the eval wrapper stack."""
    sb3, PPO, DummyVecEnv, VecMonitor, VecNormalize, gym, spaces = _import_sb3()
    np = synthetic["np"]
    venv = DummyVecEnv([lambda: _ProbeEnv(54, 25, spaces, gym)])
    vec = VecNormalize.load(str(synthetic["vn_path"]), venv)
    vec.training = False
    vec.norm_reward = False
    env = VecMonitor(vec)
    model = PPO.load(str(synthetic["ckpt"]), env=env, device="cpu")

    raw, normalized = _fixtures(synthetic["vec"], np)
    raw, normalized = raw[:1], normalized[:1]
    action, _ = model.predict(normalized, deterministic=True)
    env.step(action)  # action travels VecMonitor -> VecNormalize -> ProbeEnv
    received = venv.envs[0].actions[-1]
    with torch.no_grad():
        exported = synthetic["scripted"](torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(received, exported[0], atol=2e-5, rtol=0)


# --- residual_wbc: incompatible sources are rejected -----------------------


def _save_vec(vec, path, venv):
    # Re-saving an unpickled VecNormalize fails (SB3's __getstate__ drops
    # attributes that __setstate__ does not restore). Rebuild a fresh wrapper
    # and copy only the statistics the exporter reads.
    from stable_baselines3.common.vec_env import VecNormalize
    fresh = VecNormalize(venv, norm_obs=vec.norm_obs,
                         norm_reward=vec.norm_reward, clip_obs=vec.clip_obs,
                         epsilon=vec.epsilon)
    fresh.obs_rms = vec.obs_rms
    fresh.training = False
    fresh.save(str(path))


def _expect_reject(monkeypatch, tmp_path, ckpt, vn, needle):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as err:
        _run_export(monkeypatch, ckpt, out, vn=vn)
    assert needle.lower() in str(err.value).lower()
    assert not (out / "policy.pt").exists()


def test_residual_wbc_requires_normalizer(monkeypatch, synthetic, tmp_path):
    import shutil
    bare = tmp_path / "bare"
    bare.mkdir()
    ckpt = bare / "model.zip"
    shutil.copy2(synthetic["ckpt"], ckpt)  # no sibling vecnormalize
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as err:
        _run_export(monkeypatch, ckpt, out, vn=None)
    # The derived <checkpoint>_vecnormalize.pkl path does not exist here.
    assert "REQUIRES" in str(err.value)


def test_residual_wbc_rejects_61_normalizer(monkeypatch, synthetic, tmp_path):
    import numpy as np
    with open(synthetic["vn_path"], "rb") as f:
        vec = pickle.load(f)
    vec.obs_rms.mean = np.concatenate([vec.obs_rms.mean, np.zeros(7)])
    vec.obs_rms.var = np.concatenate([vec.obs_rms.var, np.ones(7)])
    bad = tmp_path / "bad61_vecnormalize.pkl"
    _save_vec(vec, bad, synthetic["venv"])
    _expect_reject(monkeypatch, tmp_path, synthetic["ckpt"], bad, "61")


def test_residual_wbc_rejects_norm_obs_disabled(monkeypatch, synthetic,
                                               tmp_path):
    with open(synthetic["vn_path"], "rb") as f:
        vec = pickle.load(f)
    vec.norm_obs = False
    bad = tmp_path / "no_norm_vecnormalize.pkl"
    _save_vec(vec, bad, synthetic["venv"])
    _expect_reject(monkeypatch, tmp_path, synthetic["ckpt"], bad, "norm_obs")


def test_residual_wbc_rejects_privileged_observation_width(monkeypatch,
                                                           synthetic,
                                                           tmp_path):
    # A 61-dim policy with the 54-dim normalizer: the normalizer is fine, but
    # the checkpoint would require the privileged actor tail.
    model, vec, venv, ckpt, vn = _make_sb3_fixture(
        tmp_path, obs_dim=61, action_dim=25)
    _expect_reject(monkeypatch, tmp_path, ckpt, synthetic["vn_path"],
                   "observation width")


def test_residual_wbc_rejects_wrong_action_width(monkeypatch, tmp_path):
    model, vec, venv, ckpt, vn = _make_sb3_fixture(
        tmp_path, obs_dim=54, action_dim=12)
    _expect_reject(monkeypatch, tmp_path, ckpt, vn, "action width")


# --- joint_pd regression ----------------------------------------------------


def _make_joint_pd_checkpoint(path):
    torch.manual_seed(3)
    state = {
        "actor.0.weight": torch.randn(16, 54) * 0.1,
        "actor.0.bias": torch.randn(16) * 0.1,
        "actor.2.weight": torch.randn(12, 16) * 0.1,
        "actor.2.bias": torch.randn(12) * 0.1,
    }
    torch.save({"model_state_dict": state, "iter": 1500}, path)
    return state


def test_joint_pd_export_is_unchanged(monkeypatch, tmp_path):
    ckpt = tmp_path / "model_1500.pt"
    state = _make_joint_pd_checkpoint(ckpt)
    out = tmp_path / "joint_pd"
    assert _run_export(monkeypatch, ckpt, out, line="joint_pd") is None

    manifest = json.loads((out / "policy_manifest.json").read_text())
    # Legacy manifest surface must stay byte-for-byte meaningful.
    assert manifest["line"] == "joint_pd"
    assert (manifest["obs_dim"], manifest["action_dim"]) == (54, 12)
    assert (manifest["policy_dt"], manifest["decimation"]) == (0.02, 10)
    assert manifest["action_scale"] == 0.25
    assert manifest["normalization"] == \
        "none (actor consumes scaled observations)"
    assert "manifest_version" not in manifest
    assert manifest["checkpoint_iter"] == 1500

    scripted = torch.jit.load(str(out / "policy.pt"))
    obs = torch.randn(54)
    with torch.no_grad():
        z = state["actor.0.weight"] @ obs + state["actor.0.bias"]
        # ELU, as built by build_actor_from_state_dict.
        h = torch.where(z > 0, z, torch.expm1(z))
        eager = state["actor.2.weight"] @ h + state["actor.2.bias"]
        out_action = scripted(obs)
    torch.testing.assert_close(out_action, eager, atol=1e-6, rtol=0)


# --- real checkpoint parity (optional) -------------------------------------


_HAVE_EVAL_ENV = importlib.util.find_spec("ula_envs") is not None


@pytest.mark.skipif(
    not REAL_CHECKPOINT.is_file() or not _HAVE_EVAL_ENV,
    reason="gitignored checkpoint or the ula_envs training wheel is absent")
def test_real_checkpoint_parity(monkeypatch, tmp_path):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    import numpy as np

    out = tmp_path / "real"
    assert _run_export(monkeypatch, REAL_CHECKPOINT, out,
                       vn=REAL_CHECKPOINT.with_name(
                           REAL_CHECKPOINT.stem + "_vecnormalize.pkl"),
                       sys_path="/app/src/training") is None
    manifest = json.loads((out / "policy_manifest.json").read_text())
    assert manifest["parity"]["max_abs_error_env_action"] <= 2e-5
    assert manifest["normalization"]["clip_obs"] == 10.0

    with open(manifest["normalization"]["source"], "rb") as f:
        vec = pickle.load(f)
    with open(REAL_CHECKPOINT, "rb") as f:
        f.read(1)  # keep the path explicit for readers
    old = sys.path[:]
    sys.path.insert(0, "/app/src/training")
    try:
        model = PPO.load(str(REAL_CHECKPOINT), device="cpu")
    finally:
        sys.path[:] = old
    scripted = torch.jit.load(str(out / "policy.pt"))

    mean = np.asarray(vec.obs_rms.mean, dtype=np.float64)
    std = np.sqrt(np.asarray(vec.obs_rms.var, dtype=np.float64) + vec.epsilon)
    rng = np.random.default_rng(13)
    raw = np.concatenate([
        mean + rng.normal(size=(64, 54)) * std,
        mean + rng.normal(size=(16, 54)) * std * 30.0,
    ]).astype(np.float32)
    expected, _ = model.predict(vec.normalize_obs(raw), deterministic=True)
    with torch.no_grad():
        exported = scripted(torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(exported, expected, atol=2e-5, rtol=0)
