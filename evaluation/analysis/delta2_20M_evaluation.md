# Delta2 20M evaluation

Delta2 retains Delta's asymmetric 54-observation actor and 61-observation
critic. It changes only the learning-rate schedule: 10M steps from scratch at
`1e-5`, followed by a 10M continuation at `1e-6`. Both stages use the Delta
environment, fixed learning rates, adaptive LR disabled, and `target_kl=0.01`.

## Training

Each requested 10M stage completed at the next PPO rollout boundary, producing
10,092,544 steps per stage and 20,185,088 total environment steps.

| Stage | LR | Final reward | Final episode length | Timeout fraction | Critic explained variance | Approx. KL |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1e-5 | 515.63 | 795.96 | 0.545 | 0.889 | 0.00227 |
| 2 | 1e-6 | 554.71 | 848.08 | 0.647 | 0.888 | 0.00127 |

The existing 100-episode post-training evaluator reported 546.84 +/- 187.31
after stage 1 and **600.63 +/- 169.99** after stage 2.

Final artifacts:

- model SHA-256: `1d25070ff218658978efbeca882152aa85d604d40321bd6cb42689aad96be65f`
- VecNormalize SHA-256: `968e7c60255bf43a4760519ef3b106d2865156ad2e3f8dcaa8ea09ccaed56db0`
- manifest SHA-256: `37133488e59a8d104bc46bfbffac8117ad5a62c790ac5f56e1bc1841a99fd84f`

Reloading the final model confirmed actor input dimension 54 and critic input
dimension 61. Changing only observations 54-60 produced exactly zero actor
change and changed the critic value.

## Stored-baseline screen

Delta2 passed the 16/16 no-force gate. The screen used seed 42 and the committed
400-run WBIC J50 table without rerunning WBIC.

| Direction | WBIC J50 (N.s) | Screen J50 ratio |
|---|---:|---:|
| Forward | 47.46 | 0.990 |
| Backward | 62.61 | 0.836 |
| Left | 17.43 | >1.262 |
| Right | 20.30 | >1.232 |
| Up | 40.85 | 1.070 |
| Down | 88.30 | 1.139 |

The mean screen ratio was 1.088 and the worst-axis ratio was 0.836 (backward).

## Held-out final evaluation

The held-out test used seed 4242, 32 no-force episodes, and 64 episodes per
direction at WBIC's stored J50. A direction counts as beating WBIC only when
the 95% Wilson lower bound exceeds 0.5. Delta2 passed no-force 32/32.

| Direction | Test impulse (N.s) | Survived | Survival | 95% Wilson CI | Beats WBIC threshold |
|---|---:|---:|---:|---:|---|
| Forward | 47 | 41/64 | 0.641 | [0.518, 0.747] | Yes |
| Backward | 63 | 23/64 | 0.359 | [0.253, 0.482] | No |
| Left | 17 | 64/64 | 1.000 | [0.943, 1.000] | Yes |
| Right | 20 | 64/64 | 1.000 | [0.943, 1.000] | Yes |
| Up | 41 | 53/64 | 0.828 | [0.718, 0.901] | Yes |
| Down | 88 | 64/64 | 1.000 | [0.943, 1.000] | Yes |

Delta2 beats the stored WBIC threshold in 5/6 directions and has mean survival
0.805 at those thresholds. Compared with Delta, it resolves forward as a win
but regresses backward from 41/64 to 23/64. Delta retains the better worst-axis
result and slightly higher mean survival (0.807 versus 0.805).
