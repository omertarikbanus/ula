# Ours v1 velocity-kick evaluation — results

Model `/app/envpool/data/v1_ours_stage2/quadruped_ppo_model.zip` · seed 42 · `body_latched_at_onset` · push `set` · 100 episodes/cell · survival-only

See PROVENANCE.txt for commits, hashes and the protocol caveat.

## Survivors per 100 episodes

| kick (m/s) | fwd | back | left | right | up | down |
|---|---|---|---|---|---|---|
| 0.5 | 100 | 100 | 100 | 100 | 100 | 100 |
| 1.0 | 100 | 100 | 100 | 97 | 100 | 100 |
| 1.5 | 100 | 100 | 90 | 65 | 100 | 100 |
| 2.0 | 100 | 89 | 55 | 20 | 91 | 100 |
| 2.5 | 100 | 85 | 22 | 0 | 12 | 100 |
| 3.0 | 56 | 85 | 2 | 0 | 3 | 100 |
| 3.5 | 52 | 64 | 0 | 0 | 0 | 100 |
| 4.0 | 45 | 29 | 0 | 0 | 0 | 100 |
| 4.5 | 31 | 16 | 0 | 0 | 0 | 86 |
| 5.0 | 10 | 3 | 0 | 0 | 0 | 61 |
| 5.5 | 2 | 0 | – | – | – | 52 |
| 6.0 | 0 | – | – | – | – | 36 |
| 6.5 | – | – | – | – | – | 26 |
| 7.0 | – | – | – | – | – | 13 |
| 7.5 | – | – | – | – | – | 6 |
| 8.0 | – | – | – | – | – | 0 |

No-kick control: **100/100**. `–` = not run (already extinguished).

## Stopping magnitude and J50

| direction | J50 (m/s) | stop (m/s) | last surviving rung |
|---|---|---|---|
| fwd | 3.64 | 6.0 | 5.5 (2/100) |
| back | 3.70 | 5.5 | 5.0 (3/100) |
| left | 2.08 | 3.5 | 3.0 (2/100) |
| right | 1.67 | 2.5 | 2.0 (20/100) |
| up | 2.26 | 3.5 | 3.0 (3/100) |
| down | 5.56 | 8.0 | 7.5 (6/100) |

Ranking, weakest first: **right** (1.67) < **left** (2.08) < **up** (2.26) < **fwd** (3.64) < **back** (3.70) < **down** (5.56)

70 cells · 7000 episodes · 0 failures · 10.0 m/s ceiling never reached.
