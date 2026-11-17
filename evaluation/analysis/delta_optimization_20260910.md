# Delta checkpoint optimization

The search continued the saved Delta-family models with the existing EnvPool
training and evaluation pipelines. Every 10M-step continuation retained
checkpoints at approximately 2M-step intervals. Previously evaluated WBIC and
Delta baselines were reused rather than rerun.

## Search rounds

| Parent | Continuation | Built-in final reward | Screen selection | Held-out result |
|---|---:|---:|---|---|
| Delta2 20M | 10M at 1e-6 | 625.91 +/- 164.03 | 28M: worst ratio 0.936, mean 1.105 | 4/6 wins, mean 0.773, worst 0.312 |
| Delta2 20M | 10M at 1e-7 | 631.41 +/- 155.53 | 22M: worst ratio 0.836, mean 1.094 | 4/6 wins, mean 0.784, worst 0.359 |
| Delta 20M | 10M at 1e-7 | 557.82 +/- 183.62 | 26M: worst ratio 0.893, mean 1.109 | **5/6 wins, mean 0.828, worst 0.531** |

The rising Delta2 training rewards did not transfer to held-out robustness.
The 1e-7 Delta2 screen also selected its first checkpoint, and later
checkpoints did not improve its worst-axis score. This is the stopping signal
for that trajectory.

## Selected model

The selected model is the original Delta 20M checkpoint continued for
6,000,384 steps at a fixed learning rate of 1e-7, for 26,000,384 total steps.
It passed the 32/32 no-force control gate.

| Direction | Test impulse (N.s) | Survived | Survival | 95% Wilson CI | Beats WBIC threshold |
|---|---:|---:|---:|---:|---|
| Forward | 47 | 34/64 | 0.531 | [0.411, 0.648] | No |
| Backward | 63 | 45/64 | 0.703 | [0.582, 0.801] | Yes |
| Left | 17 | 64/64 | 1.000 | [0.943, 1.000] | Yes |
| Right | 20 | 59/64 | 0.922 | [0.830, 0.966] | Yes |
| Up | 41 | 52/64 | 0.812 | [0.700, 0.889] | Yes |
| Down | 88 | 64/64 | 1.000 | [0.943, 1.000] | Yes |

Compared with the previous Delta result, mean survival increased from 0.807 to
0.828 and worst-axis survival increased from 0.516 to 0.531. Backward survival
rose from 41/64 to 45/64 and right survival rose from 56/64 to 59/64. Forward
survival rose from 33/64 to 34/64, but its Wilson lower bound remains below 0.5,
so the model still records five statistical wins out of six.

Canonical artifacts in the EnvPool repository:

- `data/delta_best/quadruped_ppo_model.zip`
- `data/delta_best/quadruped_ppo_model_vecnormalize.pkl`
- model SHA-256: `1c2c9823a566884250305938ca2088fe98804ab08999674e79cb51d51fcd205a`
- VecNormalize SHA-256: `2664fd1744bfe637ea65d851a0a7b396d6d5ecf8ae5a60d43ff39236c43dc034`
