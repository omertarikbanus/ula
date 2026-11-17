# Delta 20M evaluation

Delta changes the learning interface while retaining Gamma5's dynamics,
commands, disturbances, rewards, and controller stack. The actor receives the
existing 54 observations. The critic additionally receives the applied external
force in world XYZ and four physical foot-contact flags, for 61 observations in
total.

## Training

The first Delta run used the Gamma5 stage-2 optimizer settings: fixed learning
rate `1e-6`, adaptive learning rate disabled, and PPO `target_kl=0.01`. It ran
from scratch with 256 environments for one requested 20M-step stage. PPO's
rollout granularity produced a saved timestep count of **20,054,016**.

The last rollout reported `ep_rew_mean=557.69`, `ep_len_mean=840.72`, critic
`explained_variance=0.871`, and `approx_kl=0.00124`. The existing 100-episode
post-training evaluator reported **595.96 +/- 171.15** mean reward.

Artifacts:

- model SHA-256: `8c80883a6cba27898dce80b4403336728481fdc1a922d2f4c23ed406df205491`
- VecNormalize SHA-256: `442d57e78808791a944a659e521ba503a461320d24ee152a59e3d0cfd4b363ad`
- manifest SHA-256: `0e6b1e9af7389f3666b3680588ec2ebf8e34e6a7a11368e61c8367d645de5694`

Reloading the final model confirmed actor input dimension 54 and critic input
dimension 61. Changing only observations 54-60 produced exactly zero change in
the actor distribution and changed the critic value.

## Stored-baseline screen

Command:

```text
python3 evaluations/run.py select \
  --candidate delta_20M=/app/envpool/data/delta/quadruped_ppo_model.zip \
  --run-dir 20260909_delta_20M_screen
```

This uses the committed 400-run, gait-phase-locked WBIC J50 values. It does not
rerun WBIC. Delta passed the no-force gate in 16/16 episodes.

| Direction | WBIC J50 (N.s) | Screen rungs: impulse, survival | Screen J50 ratio |
|---|---:|---|---:|
| Forward | 47.46 | 24: 16/16; 47: 6/16; 59: 5/16 | 0.893 |
| Backward | 62.61 | 31: 16/16; 63: 9/16; 78: 3/16 | 1.046 |
| Left | 17.43 | 9: 16/16; 17: 16/16; 22: 12/16 | >1.262 |
| Right | 20.30 | 10: 16/16; 20: 14/16; 25: 13/16 | >1.232 |
| Up | 40.85 | 20: 16/16; 41: 10/16; 51: 0/16 | 1.053 |
| Down | 88.30 | 44: 16/16; 88: 16/16; 110: 2/16 | 1.139 |

The mean screen ratio was 1.104 and the worst-axis ratio was 0.893 (forward).

## Held-out final evaluation

Command:

```text
python3 evaluations/final_eval.py \
  --candidate delta_20M=/app/envpool/data/delta/quadruped_ppo_model.zip \
  --run-dir 20260909_delta_20M_final
```

This uses held-out seed 4242 and tests survival at WBIC's stored J50. A direction
counts as beating WBIC only when the 95% Wilson lower bound exceeds 0.5. Delta
passed the separate no-force control in 32/32 episodes.

| Direction | Test impulse (N.s) | Survived | Survival | 95% Wilson CI | Beats WBIC threshold |
|---|---:|---:|---:|---:|---|
| Forward | 47 | 33/64 | 0.516 | [0.396, 0.634] | No |
| Backward | 63 | 41/64 | 0.641 | [0.518, 0.747] | Yes |
| Left | 17 | 64/64 | 1.000 | [0.943, 1.000] | Yes |
| Right | 20 | 56/64 | 0.875 | [0.772, 0.935] | Yes |
| Up | 41 | 52/64 | 0.812 | [0.700, 0.889] | Yes |
| Down | 88 | 64/64 | 1.000 | [0.943, 1.000] | Yes |

Delta beats the stored WBIC threshold in **5/6 directions** under this decision
rule. Its mean survival at the six thresholds is 0.807. Forward is statistically
unresolved around baseline rather than a confirmed win.

The Gamma5 stage-2 checkpoint and its completed evaluation were not present in
the workspace or any fetched remote ref on 2026-09-09. Consequently this note
makes no direct Delta-vs-Gamma5 performance claim and Gamma5 was not rerun.
