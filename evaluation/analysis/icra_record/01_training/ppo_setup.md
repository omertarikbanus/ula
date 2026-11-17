# PPO configuration

Stable-Baselines3 PPO over EnvPool vectorised environments. Every value below
is read from source, not from memory:
`envpool/examples/common/utils.py:44-86` and `envpool/examples/train.py`.

## Hyperparameters

| parameter | value | note |
|---|---|---|
| policy | `MlpPolicy` | |
| `net_arch` | `pi=[256, 128]`, `vf=[256, 128]` | separate heads, no shared trunk |
| `activation_fn` | `Tanh` | |
| `log_std_init` | -3.0 | initial action std ≈ **0.050** |
| `full_std` | `False` | one std per action dim, state-independent |
| `learning_rate` | `1e-5` base (`FIXED_LEARNING_RATE`) | overridden per stage, see `runs.md` |
| `n_steps` | 512 | per env |
| `batch_size` | 1024 | |
| `n_epochs` | 10 | |
| `gamma` | 0.995 | |
| `gae_lambda` | 0.97 | |
| `clip_range` | 0.1 | |
| `clip_range_vf` | 0.2 | |
| `target_kl` | 0.01 | |
| `max_grad_norm` | 0.1 | |
| `ent_coef` | 0.01 | |
| `vf_coef` | 1.0 | |
| `num_envs` | 256 | |
| `max_episode_steps` | 1000 | |
| observation normalisation | `VecNormalize` | saved alongside each checkpoint |

Rollout per update: 256 envs × 512 steps = **131,072 transitions**, minibatched
at 1024 over 10 epochs.

## Two settings that are easy to misreport

**`ent_coef = 0.01` is not the legged-gym value in effect.** It is numerically
the RSL-RL / legged_gym constant, but `log_std_init = -3.0` starts the action
std at 0.050 against RSL-RL's 1.0, so the entropy bonus is doing a
structurally different job here. The source comment records a measured
divergence at the previous value of 0.05: action std climbed 0.050 → 0.275
over one 17 M-step run while reward fell. A paper should not cite this as
"standard legged-gym hyperparameters".

**The KL-adaptive learning rate was disabled** for the runs that produced both
evaluated policies (`--adaptive-lr 0`). An adaptive controller exists in
`train.py:205` (`AdaptiveLRCallback`) and was used by earlier generations;
disabling it keeps `target_kl` at 0.01 rather than letting it drift out to the
4× backstop (0.04) that earlier generations baked into their weights. Learning
rate is therefore a fixed per-stage constant, listed in `runs.md`.

Additional per-run bounds recorded in the stage-3 manifest: `std_max = 0.3`,
`std_min = 0.05`.
