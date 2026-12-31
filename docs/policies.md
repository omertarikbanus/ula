# Policies

Which policies exist, how each was trained and how well it does. The checkpoints and the
evaluation results are not part of the repository.

A policy is named `pi_<family>_<version>`, and its training run carries the same
name (`data/<name>/`, `RUN.md` there).

- **family**, two digits: the policy's interface and training recipe
  (environment, observations, actions, push curriculum). A change to any of
  them starts a new family.
- **version**, four digits `MMmm`: `MM` is the major version, raised by a
  change that needs retraining (controller, reward, physics); `mm` is the
  minor version, raised for a retrain of the same code (another seed or
  hyperparameters).
- **platform**, the version's first digit: `0` for ULA's CPU trainer, `4` for
  its GPU trainer on an H100; `1`-`3` for the former ula-gpu by hardware, `1`
  CPU, `2` an A100, `3` a T4. `pi_00_3100` is `pi_00_0100`'s code and recipe
  trained by ula-gpu on a T4.

## Families

| family | what it is |
|---|---|
| `00` | Residual policy over MPC+WBIC ("Ours" in the paper): `QuadrupedWBC-v0`, 54 observations, 25 actions, Epsilon's recipe (`envpool_train_ramp123.toml`, 85 M steps, flags in [Training](training.md)). Major version `00` is the paper's Epsilon line, named before this scheme (`epsilon_s0`-`s2`). |
| `01` | Estimator-observations pilot ([Environments](environments.md#observations)): family 00's recipe on `QuadrupedWBC-v2` (93 inputs). The major version is the condition: `01` B, `02` E1, `03` E2, `04` P1, `05` T, `06` C0, `07` C2, `08` C3. |
| `02` | Uneven ground: family 00's recipe on `QuadrupedWBC-v3` (105 inputs, schedule contact flags) and `envpool_train_ramp123_rough.toml` with `--terrain-max-height 0.16` (bump levels 0-16 cm per robot). Trained after the six bughunt fixes (main 18561ce): the push ramp now really reaches 2 and 3 m/s at 8.1 M and 24.3 M steps. The major version is the condition: `01` schedule only, `02` + `est_leg`, `03` + `true_foot`. |
| `03` | Obstacle course, blind: `QuadrupedWBC-v0` with a bump input (55 inputs) and the swing height as a 26th action, `envpool_train_course.toml`, `--terrain-course --swing-height-action --bump-reflex`. Kicks of up to 1 m/s every 5 s instead of the push ramp; the controller follows the ground's slope. See [Environments](environments.md#rewards-termination-and-terrain). |
| `04` | Uneven ground on the GPU: `QuadrupedWBC-v3` (105 inputs) in `src/rl_env/gpu` with `--terrain-max-height 0.16`, `follow_ground = true` (`envpool.toml`), 85 M steps, 4,096 robots, 64-step rounds (`--n-steps 64 --batch-size 4096 --learning-rate 4e-5 --std-init 0.30 --std-max 0.50 --ent-coef 0.01`, ~17 min train + 2 min score on one H100). Major version is the condition: `41` no force inputs (`schedule`), `42` `est_leg` (`schedule`), `43` `est_foot,est_body` with `estimate` contact flags, `44` `true_foot` with `truth` contact flags; minor version is the seed (`00`–`02`). |

Families 00 and 01 were trained with the policy's own velocity residual added to
input 0, the forward-speed command. The environment now writes the user's command
there, so evaluate those two families with the code before that change (`8ac1adf`).
Their kicks reached 2 and 3 m/s after about 0.7 M and 2.2 M steps, not after 8.1 M and
24.3 M: the ramp counted physics steps then (fixed in `c0f3393`).

Scores measured with the code between `270458e` (19 December 2026) and `5556806`
(31 December) are too low for upward kicks: the controller folded the legs in the air
and ignored the policy's footholds. With `follow_ground` on, `pi_01_0100` survives 93 instead of 36
of 100 upward kicks of 3 m/s, `pi_00_0100` 95 instead of 39 and `pi_02_0200` 94 instead
of 73.

## Versions

| policy | what changed | seed | parent | status |
|---|---|---|---|---|
| `pi_00_0100` | Knee-limit fixes: the WBC knee floor moves from 0.3 rad to the URDF limit + 0.05 rad (0.888 rad), and the reward subtracts 1.0 per rad that a knee is below 0.932 rad (legged_gym's joint-limit penalty, 90 % soft range). | 0 | Epsilon s0 | trained (TRUBA job 7180385, 85 M steps, 2 h 14 min). HR stance near the knee limit 13 % (repro 42 % on this build). Paper sweep (`261211_full_pi_00_0100`): 82.0 (Epsilon s0 76.3, repro 77.0 on the old build). Trained before the noise-seeding fix |
| `pi_01_0200` | E1: also observes the estimated foot forces (`--obs-blocks est_foot`). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained: TRUBA debug job 7180976 (orfoz, 56 cores, 85 M steps); an orfoz queue attempt was cancelled (estimated 13 h wait) |
| `pi_01_0300` | E2: also observes the estimated foot forces and body force (`--obs-blocks est_foot,est_body`). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained (TRUBA debug job 7181601, 2 h 26 min). HR stance near the knee limit 8 %. Paper sweep (`261211_full_pi_01_0300`): 83.1 |
| `pi_01_0100` | B: no extra inputs (v2 blocks zero, schedule contact flags). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained (orfoz, outside debug). HR stance near the knee limit 12 %. Paper sweep (`261211_full_pi_01_0100`): 83.5 |
| `pi_01_0400` | P1: also observes the true foot forces (`--obs-blocks true_foot`). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained (orfoz, outside debug). HR stance near the knee limit 14 %. Paper sweep (`261211_full_pi_01_0400`): 81.4 |
| `pi_01_0500` | T: also observes the measured joint torques (`--obs-blocks torque`). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained (orfoz, outside debug). HR stance near the knee limit 9 %. Paper sweep (`261211_full_pi_01_0500`): 82.1 |
| `pi_01_0600` | C0: no contact flags (`--contact-flags none`). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained (orfoz, outside debug). HR stance near the knee limit 27 %. Paper sweep (`261211_full_pi_01_0600`): 81.7 |
| `pi_01_0700` | C2: estimated contact flags (`--contact-flags estimate`). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained (orfoz, outside debug). HR stance near the knee limit 11 %. Paper sweep (`261211_full_pi_01_0700`): 81.8 |
| `pi_01_0800` | C3: true contact flags (`--contact-flags truth`). Knee-limit fixes and the noise-seeding fix. | 0 | `pi_00_0100` | trained (orfoz, outside debug). HR stance near the knee limit 14 %. Paper sweep (`261211_full_pi_01_0800`): 82.5 |
| `pi_02_0100` | Schedule only (`--obs-blocks ''`). | 0 | `pi_01_0100` | trained (TRUBA debug, orfoz, 2.5 h). Bumps, 12 cm with pushes: falls 18.6 % (`data/tmp/bumps_train_261219/RESULTS.md`). Paper sweep (`261220_full_pi_02_0100`): 80.4 |
| `pi_02_0101` | `pi_02_0100` with more exploration noise from the start: std 0.30 at step 0 and at most 0.50, entropy 0.01 (`--std-init 0.30 --std-max 0.50 --ent-coef 0.01`). | 0 | `pi_02_0100` | trained (TRUBA debug, orfoz, 2.5 h). Bumps, 12 cm with pushes: falls 12.1 % (z -3.1 vs `pi_02_0100`); without pushes on 16 cm bumps 4.5 % vs 2.3 % (z +1.9) (`data/tmp/bumps_train_261219/RESULTS.md`) |
| `pi_02_0200` | Also observes the per-leg force estimate (`--obs-blocks est_leg`). | 0 | `pi_01_0100` | trained (TRUBA debug, orfoz, 2.5 h). Bumps, 12 cm with pushes: falls 12.5 % (z -3.0 vs `pi_02_0100`) (`data/tmp/bumps_train_261219/RESULTS.md`). Paper sweep (`261220_full_pi_02_0200`): 81.1 |
| `pi_02_0300` | Also observes the true foot forces (`--obs-blocks true_foot`), the upper limit. | 0 | `pi_01_0100` | trained (TRUBA debug, orfoz, 2.5 h). Bumps, 12 cm with pushes: falls 14.6 % (z -1.9 vs `pi_02_0100`) (`data/tmp/bumps_train_261219/RESULTS.md`). Paper sweep (`261220_full_pi_02_0300`): 81.9 |
| `pi_04_4100`–`4102` | Bumps on H100, no force inputs (`--obs-blocks=`, `schedule` flags), `--n-steps 64 --std-max 0.50 --ent-coef 0.01`. | 0–2 | none | trained (H100 `1747546`, `1747550`, `1747554`, 16.9 min each). Official CPU 12-kick mean: **86.8 %** (85.3, 86.0, 89.2; down 4 m/s: 40.7 %). GPU score: 86.6 % kicks, bumps falls **1.1 / 11.9 / 43.9 %** (flat / 12 cm / 16 cm) |
| `pi_04_4200`–`4202` | Bumps on H100, per-leg estimated foot forces (`--obs-blocks est_leg`, `schedule` flags). | 0–2 | none | trained (H100 `1747547`, `1747551`, `1747555`, 17.0 min each). Official CPU 12-kick mean: **88.8 %** (91.7, 86.3, 88.3; down 4 m/s: 60.0 %). GPU score: 89.4 % kicks, bumps falls **0.8 / 10.6 / 43.7 %** |
| `pi_04_4300`–`4302` | Bumps on H100, stacked foot + body disturbance forces and force-estimated contacts (`--obs-blocks est_foot,est_body --contact-flags estimate`). | 0–2 | none | trained (H100 `1747548`, `1747552`, `1747556`, 17.4 min each). Official CPU 12-kick mean: **89.8 %** (90.2, 88.4, 90.9; down 4 m/s: 62.0 %). GPU score: 89.4 % kicks, bumps falls **1.2 / 11.0 / 42.7 %** |
| `pi_04_4400`–`4402` | Bumps on H100, true foot forces and true contacts (`--obs-blocks true_foot --contact-flags truth`). | 0–2 | none | trained (H100 `1747549`, `1747553`, `1747557`, 16.9 min each). Official CPU 12-kick mean: **87.9 %** (90.1, 88.8, 84.8; down 4 m/s: 50.7 %). GPU score: 88.3 % kicks, bumps falls **2.0 / 12.4 / 45.6 %** (higher on GPU bumps due to Warp 3.11 height-field force spikes) |

Flat-ground CPU vs GPU parity on `QuadrupedWBC-v3` (`est_leg`, `std-max 0.30`, `ent-coef 0.05`, `follow_ground = true`, 85 M steps): `261231_cpuflight_leg_s0` (56-core `orfoz`, 2 h 27 min) reached final reward 793.7 and **87.8 %** official CPU 12-kick mean (down 4 m/s: 30 %); `261231_gpuflight_leg_s0`, `_s1` and `261231_gpuflight_body_s0` (one H100, 10.4–11.0 min) reached final rewards 793.9–802.1 and **84.9 / 85.5 / 85.7 %** (matching on 11 kicks, 92.1–93.1 % vs 93.0 %; gap solely on down 4 m/s, 2–6 % vs 30 %). Raising rounds to 64 steps on bumps (`--n-steps 64 --std-max 0.50 --ent-coef 0.01`, `261231_gpubumps_long_s0`, 17 min) closed that gap to **90.2 %** CPU / **92.3 %** GPU (down 4 m/s: 73 % / 78 %).
