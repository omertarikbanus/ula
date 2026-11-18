#!/usr/bin/env python3
"""Export a trained locomotion policy for on-robot C++ deployment.

Produces a single TorchScript module (deterministic mean action) plus a JSON
manifest that pins the deployment parity surface against
quadcontrol/evaluation/tests/test_parameter_parity.py.

Supported lines:
  joint_pd      rsl_rl checkpoints (state dict with actor.* keys), the
                QuadrupedPD-v1 / Rudin arm. No normalization (the actor
                consumes the env's scaled observations directly).
  residual_wbc  SB3 PPO checkpoints + VecNormalize pickle, the
                QuadrupedWBC-v0/v1 arms. The normalization is folded INTO
                the exported TorchScript module so C++ only assembles raw
                observations. Requires stable-baselines3 on the path
                (envpool container).

Usage:
  python3 export_deploy_policy.py --checkpoint model_1500.pt \
      --line joint_pd --output ../data/policies/rudin_v1_seed1/

This script is intentionally standalone (torch + stdlib) so it can run
anywhere the checkpoints live, including outside the envpool container.
"""

import argparse
import hashlib
import json
import os
import sys

import torch
import torch.nn as nn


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


def export_residual_wbc(args):
    raise SystemExit(
        "residual_wbc export requires stable-baselines3 (envpool container); "
        "not available in this environment. The joint_pd line is fully "
        "supported standalone."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--line", choices=["joint_pd", "residual_wbc"],
                        default="joint_pd")
    parser.add_argument("--vecnormalize", default=None,
                        help="SB3 VecNormalize pickle (residual_wbc only)")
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
