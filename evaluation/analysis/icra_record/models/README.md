# Evaluated checkpoints

The policy checkpoints used for every RL cell in this record, copied here so
the record is re-runnable from a fresh clone. None lives in version control at
its original location: `envpool/data/` holds ~500 MB of training history and
`quadcontrol/evaluations/results/` is gitignored outright.

| file | role | tag in the data | size |
|---|---|---|---|
| `rudin_unitree_trial1_seed1_model_1500.pt` | Rudin et al., end-to-end RL, 1500 iterations | `rl_rudin` | 4.37 MB |
| `rudin_unitree_trial1_seed1_manifest.json` | its full training provenance | — | 5.7 KB |
| `gamma5_stage3_ckpt_4000256.zip` | gamma5 @ 4M steps | `rl_X` | 1.30 MB |
| `gamma5_stage3_ckpt_4000256_vecnormalize.pkl` | its observation normaliser | `rl_X` | 59 KB |
| `gamma5_stage3_manifest.json` | full training config for the gamma5 stage-3 run | — | 24 KB |
| `gamma7_curriculum_final_model.zip` | gamma7 final | `rl_Y` | 1.30 MB |
| `gamma7_curriculum_final_model_vecnormalize.pkl` | its observation normaliser | `rl_Y` | 60 KB |
| `gamma7_curriculum_state.json` | gamma7 curriculum schedule + per-block state | — | 16 KB |
| `delta_best.zip` | Delta, privileged-critic variant, 26,000,384 steps | `rl_delta` | 1.34 MB |
| `delta_best_vecnormalize.pkl` | its observation normaliser (**61-dim**) | `rl_delta` | 67 KB |

A checkpoint is useless without its `vecnormalize.pkl`: the policy was trained on
normalised observations and the running mean/variance is not stored in the model
zip. Load both, or the actions are meaningless.

**The Rudin checkpoint is the exception and has no normaliser.** It is an
`rsl_rl` v1.0.2 state dict, not a Stable-Baselines3 zip, and that recipe does not
normalise observations — it scales them by fixed constants inside the environment
instead. Load it with `ActorCritic(48, 48, 12, ...)` and
`load_state_dict(state["model_state_dict"])`; `evaluations/core/_rl_eval.py`
dispatches on the `.pt` suffix and does this automatically. See
`../01_training/rudin_recipe.md`.

## Identity

These are the exact files the evaluation loaded, not equivalents. Every
`cell_meta.json` under `../data/raw/` records a `controller_artifact` block with
the SHA-256 of the model and normaliser it used, and all 158 cells of the
residual arms agree on one checkpoint per controller tag. Those recorded hashes
match the files here:

**The Rudin cells are the exception — their recorded hash is `null`.**
`runner.py:83` normalises a model path by appending `.zip` when it does not end
in `.zip`, which predates `.pt` checkpoints, so all 43 Rudin cells record
`model_1500.pt.zip`, a file that does not exist, and therefore hash `null`. The
evaluation itself loaded the right file — `_rl_eval.py:432` dispatches on the
`.pt` suffix before that normalisation is reached, and the `.zip` path is used
nowhere except in the metadata — but for this arm the record's identity guarantee
rests on the run directory and the copy here, not on the per-cell metadata. Fix
`_controller_artifact` before the next `.pt` run.

```
33e8bb8b6b111586e7d6af5fa4c395b273995a121cbf15a4bd0178ec64f13f0e  rudin_unitree_trial1_seed1_model_1500.pt
e34703c95f83dedbed8929439bf7a0fe7b0acb2088b7f463cc9e7d7844a6ea7b  rudin_unitree_trial1_seed1_manifest.json
eafca947e67d0b557155448b976f5ba72196ec516f8b406421a870181ed2f2d4  gamma5_stage3_ckpt_4000256.zip
ba8c8b096fdcf47e5298c56621e103b2ecaa7ed3851bbc1e4d4a0d9dc025ef74  gamma5_stage3_ckpt_4000256_vecnormalize.pkl
645ba42cad030ab7ca449c5e7640d0b5206fd7c727c27fb4167ae0aa0c8a0223  gamma7_curriculum_final_model.zip
3d8f7eacea7a7e878734c80e7a6d7fdf7e7caf85b89763de2bb49c2af9c24335  gamma7_curriculum_final_model_vecnormalize.pkl
0562de441b76f63c059d682dec287b8356f1eecb866d264327da1a412dc7f822  gamma5_stage3_manifest.json
92ee6ffead5b5003aadd6132873da6d5cfc1721e587d48b5caaf9f8d6401ccda  gamma7_curriculum_state.json
```

Verify with `sha256sum *` in this directory.

## Original locations

Paths as they appear in `cell_meta.json`, which are container paths (`/app/...`
is the repo root inside the Docker image):

- `rl_X` → `/app/envpool/data/gamma5_stage3/quadruped_ppo_model_ckpt_4000256.zip`
- `rl_Y` → `/app/quadcontrol/evaluations/results/20260908_gamma7_curriculum/final_model.zip`

On the host these are `envpool/data/gamma5_stage3/` and
`quadcontrol/evaluations/results/20260908_gamma7_curriculum/`. The originals are
still there; these are copies, and the hashes above prove they are byte-identical.

## Which checkpoint is which

`gamma5 @ 4M` is not the end of its training run — it is checkpoint 4000256 of a
10M-step stage-3 run, selected before this study began. See
`../03_results/checkpoint_trajectory/` for why that selection does not appear to
bias the result: the 4M checkpoint ties with its neighbours at 2M and 6M
(183/384 each).

`gamma7 final` is the last block of a 12-block, 30M-step curriculum whose force
ceiling ramped 40 → 97.6 N. It was **still improving** at the final block, so it
is an unconverged model and any claim about it is a claim about that specific
checkpoint, not about the recipe's ceiling. See `../01_training/runs.md`.

## Caveat — the observation space has since changed

Loading these requires the envpool build that matches the 54-dim observation and
25-dim action layout described in `../00_system/residual_formulation.md`. A
checkpoint is only as portable as its observation space.

**This has already happened.** The `delta-privileged-critic` merge on 2026-09-10
raised `RLConstants::kObservationDim` from 54 to 61 in
`envpool/mujoco/gym/humanoid.h`, appending seven privileged values (applied
world force ×3, foot contacts ×4) for an asymmetric critic. The actor's first
54 dimensions are unchanged and in the same order, but the environment now
emits 61.

Nothing in the load path handles the difference:
`examples/common/evaluation.py:load_model_and_normalization` calls
`VecNormalize.load(file, env)` with `obs_rms` of shape (54,) against a (61,)
observation space, and `PPO.load` restores a 54-wide first layer. Both fail on
shape rather than degrading quietly, which is the good outcome.

So re-running these two checkpoints requires one of:

1. an envpool **built** from before that merge. The merge changed the source
   only; envpool was deliberately not rebuilt, so an image built earlier still
   carries the 54-dim environment. Check before assuming, inside the container:

   ```
   python -c "import envpool; e=envpool.make('Humanoid-v4','gym',num_envs=1); print(e.observation_space.shape)"
   ```

   `(54,)` means these checkpoints load; `(61,)` means they will not, and
   `make run` will have rebuilt it to 61 the next time it is invoked;
2. slicing the observation to `[..., :54]` before `predict` and rebuilding the
   normaliser statistics accordingly; or
3. loading them through `AsymmetricActorCriticPolicy` with
   `actor_obs_dim=54`, which is what Delta's own training path already does
   (`examples/common/asymmetric_policy.py`).

None of this affects the *reported numbers* — those were measured on the 54-dim
build and the per-episode data behind them is in `../data/raw/`. It affects
re-simulation only.
