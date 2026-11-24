#!/usr/bin/env python3
"""Export a trained locomotion policy for on-robot C++ deployment.

Produces a single TorchScript module (deterministic action) plus a JSON
manifest that pins the deployment parity surface against
evaluation/tests/test_parameter_parity.py.

Supported lines:
  joint_pd      rsl_rl checkpoints (state dict with actor.* keys), the
                QuadrupedPD-v1 / Rudin arm. No normalization (the actor
                consumes the env's scaled observations directly).
  residual_wbc  SB3 PPO checkpoints + VecNormalize pickle, the
                QuadrupedWBC-v0 arms. The VecNormalize observation
                normalization is folded INTO the exported TorchScript module
                and the module output is the action the deterministic
                evaluation path feeds to env.step (mean action clipped to the
                Box bounds). Requires stable-baselines3 on the path
                (envpool container) and a VecNormalize pickle.

Usage:
  python3 export_deploy_policy.py --checkpoint model_1500.pt \
      --line joint_pd --output ../data/policies/rudin_v1_seed1/

  python3 export_deploy_policy.py \
      --checkpoint ../data/<run>/quadruped_ppo_model.zip \
      --vecnormalize ../data/<run>/quadruped_ppo_model_vecnormalize.pkl \
      --line residual_wbc --output ../data/policies/<run>/

This script is intentionally standalone (torch + stdlib) so it can run
anywhere the checkpoints live. The residual_wbc line additionally imports
stable-baselines3, numpy and gymnasium, lazily, only when that line is used.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import sys

import torch
import torch.nn as nn


# --- residual_wbc deployment contract ---------------------------------------
#
# These are the runtime facts the C++ slice consumes. They are pinned here, in
# the manifest, and by the tests next to this tool.
RESIDUAL_WBC_MANIFEST_VERSION = 2
RESIDUAL_WBC_OBS_DIM = 54
RESIDUAL_WBC_ACTION_DIM = 25
RESIDUAL_WBC_POLICY_DT = 0.01
RESIDUAL_WBC_DECIMATION = 5
RESIDUAL_WBC_CONTROLLER_DT = 0.002

# The 54-dim actor observation written by
# src/rl_env/quadruped_wbc.h::FillObservation (indices 0-53). The 61-dim
# QuadrupedWBC-v1 task appends simulator-only values at 54-60; the actor never
# consumes them, and this exporter refuses a source that needs them.
RESIDUAL_WBC_OBS_LAYOUT = [
    {"indices": [0], "name": "cmd_vx",
     "note": "effective desired body-frame forward velocity after the previous "
             "action's residual and clipping -- NOT the raw user command, and not "
             "synchronised with the action computed from this observation"},
    {"indices": [1, 3], "name": "v_body",
     "note": "estimated body-frame linear velocity"},
    {"indices": [4, 6], "name": "omega_body",
     "note": "estimated body-frame angular velocity"},
    {"indices": [7, 9], "name": "rpy",
     "note": "estimated roll, pitch, yaw"},
    {"indices": [10, 21], "name": "q",
     "note": "joint positions, leg-major (FR, FL, RR, RL) x (abad, hip, knee)"},
    {"indices": [22, 33], "name": "qd",
     "note": "joint velocities, same order as q"},
    {"indices": [34, 37], "name": "gait_contact",
     "note": "commanded gait contact flag per leg (1 stance, 0 swing)"},
    {"indices": [38, 49], "name": "foot_pos_body",
     "note": "foot position in body frame, leg-major x, y, z"},
    {"indices": [50], "name": "phase_sin",
     "note": "sin(2*pi*mean swing phase)"},
    {"indices": [51], "name": "phase_cos",
     "note": "cos(2*pi*mean swing phase)"},
    {"indices": [52], "name": "z",
     "note": "estimated base height (m)"},
    {"indices": [53], "name": "desired_h",
     "note": "NOMINAL stance height reference (m), i.e. the controller's "
             "body_height without this policy's height residual. Deliberately "
             "nominal: see quadruped_wbc.h (the reward must not be free). A "
             "robot-side builder must feed the same nominal value, NOT "
             "pBody_des[2], which includes the residual"},
]
RESIDUAL_WBC_EXCLUDED_PRIVILEGED = {
    "source_indices": [54, 60],
    "values": ["applied_world_force (3)", "simulator_foot_contact (4)"],
    "note": "critic-only in QuadrupedWBC-v1; never part of the actor input",
}

# Decode of the 25 normalized outputs. The ranges are controller config; the
# defaults below are MdlRLCommandSource's, and the manifest records them so
# the C++ slice and the config can be reconciled without reading this file.
RESIDUAL_WBC_DECODE = {
    "space": "normalized, one value per channel in [-1, 1]",
    "config_section": "rl_command_source",
    "groups": [
        {"indices": [0, 2], "name": "base velocity residuals",
         "mapping": "base + map(a, -1, 1, -limit, +limit)",
         "limits": {"0": "policy_linear_limit", "1": "policy_linear_limit",
                    "2": "policy_yaw_limit"},
         "defaults": {"policy_linear_limit": 0.5, "policy_yaw_limit": 0.3}},
        {"indices": [3, 14], "name": "per-leg ground reaction force targets",
         "mapping": ("[fx, fy] = map(a, -1, 1, -force_xy_limit, +force_xy_limit); "
                     "fz = map(a, -1, 1, 0, force_z_max)"),
         "defaults": {"force_xy_limit": 50.0, "force_z_max": 250.0},
         "leg_order": ["FR", "FL", "RR", "RL"]},
        {"indices": [15, 22], "name": "per-leg swing footstep xy residuals",
         "mapping": "offset = a * residual_xy_scale (z fixed at 0)",
         "defaults": {"residual_xy_scale": 0.5},
         "leg_order": ["FR", "FL", "RR", "RL"]},
        {"indices": [23], "name": "body height residual",
         "mapping": "map(a, -1, 1, -height_residual_limit, +height_residual_limit)",
         "defaults": {"height_residual_limit": 0.05}},
        {"indices": [24], "name": "gait phase delta",
         "mapping": "map(a, -1, 1, phase_delta_min, phase_delta_max)",
         "defaults": {"phase_delta_min": 0.0, "phase_delta_max": 0.01},
         "note": "phase_delta_max is 2 * MdlCtGaitScheduler::kDefaultPhaseDelta"},
    ],
    "per_channel": (
        [{"index": i, "name": n} for i, n in enumerate(
            ["body_vx_residual", "body_vy_residual", "yaw_rate_residual"])]
        + [{"index": 3 + i, "name": f"{leg}_{axis}"}
           for i, leg in enumerate(["FR", "FL", "RR", "RL"])
           for axis in ("fx", "fy", "fz")]
        + [{"index": 15 + i, "name": f"{leg}_foot_{axis}"}
           for i, leg in enumerate(["FR", "FL", "RR", "RL"])
           for axis in ("x", "y")]
        + [{"index": 23, "name": "body_height_residual"},
           {"index": 24, "name": "gait_phase_delta"}]
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_actor_from_state_dict(state_dict, prefix="actor."):
    """Rebuilds the rsl_rl ActorCritic actor MLP from its state dict.

    rsl_rl v1.0.2 stores the actor as nn.Sequential with Linears at even
    indices and the activation between them; hidden dims are inferred from
    the weight shapes so the recipe cannot silently drift.
    """
    linear_keys = sorted(
        k for k in state_dict
        if k.startswith(prefix) and k.endswith(".weight")
        and state_dict[k].dim() == 2
    )
    if not linear_keys:
        raise SystemExit(f"no '{prefix}*.weight' entries in the checkpoint")

    layers = []
    prev_out = None
    for i, key in enumerate(linear_keys):
        w = state_dict[key]
        if prev_out is not None and w.shape[1] != prev_out:
            raise SystemExit(
                f"non-contiguous actor MLP at {key}: "
                f"{w.shape[1]} != {prev_out}"
            )
        layers.append(nn.Linear(w.shape[1], w.shape[0]))
        prev_out = w.shape[0]
        if i + 1 < len(linear_keys):
            layers.append(nn.ELU())
    actor = nn.Sequential(*layers)

    missing, unexpected = actor.load_state_dict(
        {k[len(prefix):]: v for k, v in state_dict.items()
         if k.startswith(prefix)},
        strict=True,
    )
    assert not missing and not unexpected
    return actor, linear_keys[0]  # full key of the first linear, e.g. actor.0.weight


def export_joint_pd(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt \
        else ckpt
    actor, first_key = build_actor_from_state_dict(state_dict)

    obs_dim = state_dict[first_key].shape[1]
    action_dim = actor[-1].out_features

    actor.eval()

    class DeterministicPolicy(nn.Module):
        """Mean action of the Gaussian actor (what every eval script runs)."""

        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, obs):
            return self.net(obs)

    policy = DeterministicPolicy(actor)
    policy.eval()
    example = torch.zeros(obs_dim)
    # Trace only: the actor is a plain MLP (no control flow), so tracing is
    # exact, and torch.jit.script would need the sympy dependency for no
    # benefit here. The export is verified numerically against the eager
    # module below.
    with torch.no_grad():
        scripted = torch.jit.trace(policy, example)
    with torch.no_grad():
        for _ in range(4):
            probe = torch.randn(obs_dim)
            eager = actor(probe)
            out = scripted(probe)
            assert torch.allclose(eager, out, atol=1e-6), \
                "TorchScript export diverged from the eager actor"

    # Parity constants: QuadrupedPD-v1 (Rudin / GO2RoughCfg) recipe. These
    # must match test_parameter_parity.py and [rl_joint_pd] config.
    manifest = {
        "line": "joint_pd",
        "obs_dim": int(obs_dim),
        "action_dim": int(action_dim),
        "policy_dt": 0.02,
        "decimation": 10,
        "controller_dt": 0.002,
        "action_scale": 0.25,
        "clip_actions": 100.0,
        "clip_observations": 100.0,
        "stiffness": 20.0,
        "damping": 0.5,
        "default_joint_positions": [
            -0.1, -0.8, 1.5, 0.1, -0.8, 1.5, -0.1, -1.0, 1.5, 0.1, -1.0, 1.5,
        ],
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
            "commands": [2.0, 2.0, 0.25],
        },
        "obs_layout": [
            "lin_vel_body*2.0 (3)", "ang_vel_body*0.25 (3)",
            "projected_gravity (3)", "commands*[2,2,0.25] (3)",
            "(q - q_default)*1.0 (12)", "qd*0.05 (12)", "prev_action (12)",
        ],
        "activation": "elu",
        "hidden_dims": [512, 256, 128],
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_iter": ckpt.get("iter") if isinstance(ckpt, dict) else None,
        "torch_version": torch.__version__,
        "normalization": "none (actor consumes scaled observations)",
    }
    return scripted, manifest


def _residual_fail(message):
    raise SystemExit(f"residual_wbc export rejected: {message}")


def _import_residual_deps():
    """Import the SB3 stack only for the residual_wbc line."""
    try:
        import numpy as np
        import stable_baselines3
        from gymnasium import spaces
        from stable_baselines3 import PPO
        from stable_baselines3.common.policies import ActorCriticPolicy
        from stable_baselines3.common.torch_layers import FlattenExtractor
        from stable_baselines3.common.vec_env import VecNormalize
    except ImportError as exc:
        raise SystemExit(
            "residual_wbc export requires stable-baselines3, numpy and "
            f"gymnasium ({exc}); run it in the envpool container "
            "(ula-dev). The joint_pd line remains standalone."
        )
    try:
        from stable_baselines3.common.policies import (
            RecurrentActorCriticPolicy,
        )
    except ImportError:  # SB3 without recurrent policies
        RecurrentActorCriticPolicy = ()
    return {
        "np": np, "spaces": spaces, "PPO": PPO,
        "ActorCriticPolicy": ActorCriticPolicy,
        "RecurrentActorCriticPolicy": RecurrentActorCriticPolicy,
        "FlattenExtractor": FlattenExtractor,
        "VecNormalize": VecNormalize,
        "sb3_version": stable_baselines3.__version__,
    }


def _resolve_vecnormalize_path(args):
    path = args.vecnormalize
    if not path:
        base = args.checkpoint[:-4] if args.checkpoint.endswith(".zip") \
            else args.checkpoint
        path = base + "_vecnormalize.pkl"
    if not os.path.isfile(path):
        _residual_fail(
            f"no VecNormalize pickle at '{path}'. residual_wbc REQUIRES the "
            "normalizer used at evaluation time (--vecnormalize <pkl>); "
            "exporting without it would silently change the policy input."
        )
    return path


def _load_vecnormalize(path, deps):
    with open(path, "rb") as f:
        vec = pickle.load(f)
    if not isinstance(vec, deps["VecNormalize"]):
        _residual_fail(
            f"'{path}' contains {type(vec).__name__}, not an SB3 VecNormalize")
    if not vec.norm_obs:
        _residual_fail(
            f"'{path}' has norm_obs=False; there is no observation "
            "normalization to fold into the exported module")
    if vec.obs_rms is None:
        _residual_fail(f"'{path}' has no obs_rms statistics")
    return vec


def _load_residual_model(path, deps, sys_paths):
    for extra in reversed(sys_paths or []):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    try:
        model = deps["PPO"].load(path, device="cpu")
    except ModuleNotFoundError as exc:
        _residual_fail(
            f"checkpoint '{path}' needs a module that is not importable "
            f"({exc}). Re-run with --sys-path <dir> for the training tree "
            "(for example --sys-path /app/src/training).")
    except Exception as exc:  # noqa: BLE001 - surface the real load error
        _residual_fail(f"'{path}' is not a loadable SB3 PPO checkpoint: {exc}")
    return model


def _check_actor_architecture(policy):
    """Validate that the actor is a plain MLP this exporter can reproduce."""
    net = policy.mlp_extractor.policy_net
    allowed = (nn.Linear, nn.Tanh, nn.ReLU, nn.ELU, nn.LeakyReLU, nn.SiLU,
               nn.GELU)
    activations = []
    for child in net.children():
        if isinstance(child, nn.Linear):
            continue
        if isinstance(child, allowed):
            activations.append(type(child).__name__.lower())
            continue
        _residual_fail(
            f"actor MLP contains {type(child).__name__}; only Linear and "
            "stateless activations can be folded into the TorchScript module")
    linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
    if not linears:
        _residual_fail("actor policy_net has no Linear layer")
    if linears[0].in_features != RESIDUAL_WBC_OBS_DIM:
        _residual_fail(
            f"actor consumes {linears[0].in_features} features, not "
            f"{RESIDUAL_WBC_OBS_DIM}. This exporter only serves the 54-dim "
            "actor interface (the 61-dim Delta tail is critic-only and cannot "
            "be exported as an actor input).")
    action_net = policy.action_net
    if not isinstance(action_net, nn.Linear):
        _residual_fail(
            f"action_net is {type(action_net).__name__}, not Linear")
    if action_net.out_features != RESIDUAL_WBC_ACTION_DIM:
        _residual_fail(
            f"actor emits {action_net.out_features} actions, not "
            f"{RESIDUAL_WBC_ACTION_DIM}")
    if linears[-1].out_features != action_net.in_features:
        _residual_fail("actor MLP output does not feed action_net")
    return net, action_net, [m.out_features for m in linears], activations


def _as_box(space, deps, name):
    if not isinstance(space, deps["spaces"].Box) or len(space.shape) != 1:
        _residual_fail(
            f"{name} is {space!r}; residual_wbc requires a 1-D Box")
    return space


def _raw_mean(model, normalized_obs, np):
    """Deterministic mean action before SB3's Box clipping."""
    tensor = torch.as_tensor(np.asarray(normalized_obs), dtype=torch.float32)
    with torch.no_grad():
        features = model.policy.extract_features(tensor)
        latent = model.policy.mlp_extractor.forward_actor(features)
        return model.policy.action_net(latent).numpy()


def export_residual_wbc(args):
    deps = _import_residual_deps()
    np = deps["np"]

    vn_path = _resolve_vecnormalize_path(args)
    vec = _load_vecnormalize(vn_path, deps)

    mean = np.asarray(vec.obs_rms.mean, dtype=np.float64)
    var = np.asarray(vec.obs_rms.var, dtype=np.float64)
    if mean.shape != (RESIDUAL_WBC_OBS_DIM,) or \
            var.shape != (RESIDUAL_WBC_OBS_DIM,):
        seen = mean.shape[0] if mean.ndim else "scalar"
        hint = ""
        if seen == 61:
            hint = (" A 61-dim (QuadrupedWBC-v1) normalizer would require the "
                    "privileged critic tail; the actor interface is 54 dims.")
        _residual_fail(
            f"VecNormalize obs_rms has shape {mean.shape}, expected "
            f"({RESIDUAL_WBC_OBS_DIM},).{hint}")
    if vec.clip_obs is not None and not np.isfinite(vec.clip_obs):
        _residual_fail(f"VecNormalize clip_obs is not finite: {vec.clip_obs}")

    model = _load_residual_model(args.checkpoint, deps, args.sys_path)
    policy = model.policy

    if not isinstance(policy, deps["ActorCriticPolicy"]):
        _residual_fail(
            f"policy is {type(policy).__name__}, not an SB3 ActorCriticPolicy")
    recurrent = deps["RecurrentActorCriticPolicy"]
    if recurrent and isinstance(policy, recurrent):
        _residual_fail("recurrent policies are not supported")
    if getattr(policy, "use_sde", False):
        _residual_fail(
            "gSDE policies are not supported; the deterministic deployment "
            "contract is the Gaussian mean")
    if getattr(policy, "squash_output", False):
        _residual_fail("squashed (SAC-style) outputs are not supported")
    if not isinstance(policy.features_extractor, deps["FlattenExtractor"]):
        _residual_fail(
            f"features extractor is {type(policy.features_extractor).__name__}; "
            "only FlattenExtractor (plain vector observations) is supported")

    obs_space = _as_box(model.observation_space, deps, "observation_space")
    if obs_space.shape[0] != RESIDUAL_WBC_OBS_DIM:
        hint = ""
        if obs_space.shape[0] == 61:
            hint = (" (privileged QuadrupedWBC-v1 observation; the actor tail "
                    "must not be an exported input)")
        _residual_fail(
            f"checkpoint observation width is {obs_space.shape[0]}, expected "
            f"{RESIDUAL_WBC_OBS_DIM}{hint}")
    if np.asarray(obs_space.low).size != RESIDUAL_WBC_OBS_DIM:
        _residual_fail("observation_space bounds do not match the obs width")

    act_space = _as_box(model.action_space, deps, "action_space")
    if act_space.shape[0] != RESIDUAL_WBC_ACTION_DIM:
        _residual_fail(
            f"checkpoint action width is {act_space.shape[0]}, expected "
            f"{RESIDUAL_WBC_ACTION_DIM}")
    low = np.asarray(act_space.low, dtype=np.float64)
    high = np.asarray(act_space.high, dtype=np.float64)
    if low.shape != (RESIDUAL_WBC_ACTION_DIM,) or \
            high.shape != (RESIDUAL_WBC_ACTION_DIM,):
        _residual_fail("action space bounds do not match the action width")
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        _residual_fail("action space bounds are not finite")
    if not (np.allclose(low, -1.0) and np.allclose(high, 1.0)):
        _residual_fail(
            "action space is not the QuadrupedWBC Box(-1, 1, (25,)): "
            f"low={low.min()}..{low.max()} high={high.min()}..{high.max()}. "
            "SB3 clips predict() output to these bounds, so a different Box "
            "would change the env input.")

    policy_net, action_net, hidden_dims, activations = \
        _check_actor_architecture(policy)
    if not activations:
        _residual_fail("actor MLP has no activation; refusing an unverified map")

    clip_obs = float(vec.clip_obs) if vec.clip_obs is not None else math.inf

    class ResidualWBCDeploy(nn.Module):
        """Raw 54-dim observation -> the action the eval path sends to env.step.

        Order of operations mirrors the evaluation path exactly:
          VecNormalize.normalize_obs (float64 math, float32 result)
          -> deterministic Gaussian mean -> SB3 Box clip.
        """

        def __init__(self, policy_net, action_net, mean, var, epsilon, clip):
            super().__init__()
            self.policy_net = policy_net
            self.action_net = action_net
            self.register_buffer(
                "obs_mean", torch.tensor(mean, dtype=torch.float64))
            self.register_buffer(
                "obs_var", torch.tensor(var, dtype=torch.float64))
            self.register_buffer(
                "action_low", torch.tensor(low, dtype=torch.float32))
            self.register_buffer(
                "action_high", torch.tensor(high, dtype=torch.float32))
            self.epsilon = float(epsilon)
            self.clip_obs = float(clip)

        def forward(self, obs):
            x = obs.to(torch.float64)
            x = (x - self.obs_mean) / torch.sqrt(self.obs_var + self.epsilon)
            x = torch.clamp(x, -self.clip_obs, self.clip_obs)
            x = x.to(torch.float32)
            mean_action = self.action_net(self.policy_net(x))
            return torch.clamp(mean_action, self.action_low, self.action_high)

    deploy = ResidualWBCDeploy(
        copy.deepcopy(policy_net), copy.deepcopy(action_net),
        mean, var, float(vec.epsilon), clip_obs)
    deploy.eval()
    with torch.no_grad():
        scripted = torch.jit.trace(
            deploy, torch.zeros(RESIDUAL_WBC_OBS_DIM, dtype=torch.float32))

    # --- parity against the actual deterministic evaluation path ----------
    # Reference is model.predict(...) after VecNormalize, i.e. the action
    # env.step receives. Comparing only the raw mean would miss SB3's Box
    # clipping on saturated channels.
    rng = np.random.default_rng(0)
    std = np.sqrt(var + float(vec.epsilon))
    fixtures = np.concatenate([
        mean + rng.normal(size=(128, RESIDUAL_WBC_OBS_DIM)) * std,
        mean + rng.normal(size=(32, RESIDUAL_WBC_OBS_DIM)) * std * 50.0,
        mean + np.sign(rng.normal(size=(8, RESIDUAL_WBC_OBS_DIM))) * std * 100.0,
    ]).astype(np.float32)

    normalized = vec.normalize_obs(fixtures)
    env_action, _ = model.predict(normalized, deterministic=True)
    env_action = np.asarray(env_action, dtype=np.float32)
    raw_mean = _raw_mean(model, normalized, np)

    with torch.no_grad():
        exported = scripted(torch.from_numpy(fixtures)).numpy()

    err_env = float(np.max(np.abs(exported - env_action))) \
        if exported.size else 0.0
    expected = np.clip(raw_mean, low, high)
    err_clip = float(np.max(np.abs(exported - expected))) if exported.size else 0.0
    unclipped = (raw_mean > low + 1e-6) & (raw_mean < high - 1e-6)
    err_mean = float(np.max(np.abs(exported - raw_mean)[unclipped])) \
        if np.any(unclipped) else 0.0
    saturated = int(np.count_nonzero(
        (raw_mean < low - 1e-6) | (raw_mean > high + 1e-6)))

    tolerance = 2e-5
    if err_env > tolerance:
        raise SystemExit(
            f"residual_wbc export diverged from the evaluation path: "
            f"max |exported - env action| = {err_env:.3e} > {tolerance:.1e}")
    if err_clip > tolerance or err_mean > tolerance:
        raise SystemExit(
            "residual_wbc export diverged from the deterministic mean: "
            f"clip-path {err_clip:.3e}, unclipped {err_mean:.3e}")

    manifest = {
        "manifest_version": RESIDUAL_WBC_MANIFEST_VERSION,
        "line": "residual_wbc",
        "obs_dim": RESIDUAL_WBC_OBS_DIM,
        "action_dim": RESIDUAL_WBC_ACTION_DIM,
        "policy_dt": RESIDUAL_WBC_POLICY_DT,
        "decimation": RESIDUAL_WBC_DECIMATION,
        "controller_dt": RESIDUAL_WBC_CONTROLLER_DT,
        "timing": {
            "policy_rate_hz": 1.0 / RESIDUAL_WBC_POLICY_DT,
            "control_rate_hz": 1.0 / RESIDUAL_WBC_CONTROLLER_DT,
            "frame_skip": RESIDUAL_WBC_DECIMATION,
            "inference": "run the module every 5 control ticks (100 Hz) and "
                         "zero-order hold the 25 outputs between inferences",
        },
        "export_contract": {
            "input": {
                "name": "observation",
                "shape": [RESIDUAL_WBC_OBS_DIM],
                "dtype": "float32",
                "batched": False,
                "normalized": False,
                "privileged_dims": 0,
                "note": "raw QuadrupedWBC-v0 observation; VecNormalize is "
                        "folded into this module",
            },
            "output": {
                "name": "action",
                "shape": [RESIDUAL_WBC_ACTION_DIM],
                "dtype": "float32",
                "batched": False,
                "bounds": [-1.0, 1.0],
                "postprocess": "clamp to [-1, 1] after the deterministic mean",
                "contract": "environment input: the exact value the "
                            "deterministic evaluation path passes to env.step "
                            "(SB3 predict clips a Box action)",
                "raw_mean_exported": False,
            },
            "torchscript": {
                "method": "trace",
                "eval_mode": True,
                "requires_grad": False,
            },
        },
        "normalization": {
            "type": "sb3_vecnormalize",
            "folded_into_module": True,
            "source": os.path.abspath(vn_path),
            "source_sha256": sha256(vn_path),
            "norm_obs": True,
            "norm_reward": bool(vec.norm_reward),
            "epsilon": float(vec.epsilon),
            "clip_obs": None if vec.clip_obs is None else float(vec.clip_obs),
            "order": "normalize -> clip_obs -> actor MLP",
            "obs_rms_mean": mean.tolist(),
            "obs_rms_var": var.tolist(),
        },
        "actor": {
            "activation": activations,
            "hidden_dims": hidden_dims,
            "architecture": "mlp",
        },
        "obs_layout": RESIDUAL_WBC_OBS_LAYOUT,
        "excluded_privileged_observations": RESIDUAL_WBC_EXCLUDED_PRIVILEGED,
        "action_decode": RESIDUAL_WBC_DECODE,
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "torch_version": torch.__version__,
        "sb3_version": deps["sb3_version"],
        "parity": {
            "reference": "SB3 PPO.predict(obs, deterministic=True) after "
                         "VecNormalize, i.e. the action passed to env.step",
            "samples": int(fixtures.shape[0]),
            "max_abs_error_env_action": err_env,
            "max_abs_error_vs_clipped_mean": err_clip,
            "max_abs_error_vs_raw_mean_unclipped_channels": err_mean,
            "saturated_channels": saturated,
            "fixture": "128 in-distribution + 32 out-of-distribution + "
                       "8 extreme-sign raw observations",
        },
    }
    return scripted, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--line", choices=["joint_pd", "residual_wbc"],
                        default="joint_pd")
    parser.add_argument("--vecnormalize", default=None,
                        help="SB3 VecNormalize pickle (residual_wbc only; "
                             "defaults to <checkpoint>_vecnormalize.pkl)")
    parser.add_argument("--sys-path", action="append", default=[],
                        help="directory to prepend to sys.path before loading "
                             "an SB3 checkpoint with custom classes (repeatable)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    if args.line == "joint_pd":
        scripted, manifest = export_joint_pd(args)
    else:
        scripted, manifest = export_residual_wbc(args)

    os.makedirs(args.output, exist_ok=True)
    policy_path = os.path.join(args.output, "policy.pt")
    manifest_path = os.path.join(args.output, "policy_manifest.json")
    scripted.save(policy_path)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {policy_path}")
    print(f"wrote {manifest_path}")
    print(json.dumps({k: manifest[k] for k in
                      ("line", "obs_dim", "action_dim", "policy_dt",
                       "decimation")}, indent=None))


if __name__ == "__main__":
    sys.exit(main())
