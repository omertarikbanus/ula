# Environments

Find the inputs, outputs and training behavior of each EnvPool task.
With the wheel installed, run from the repository root:

```bash
make smoke
```

Expect the task dimensions and an `OK` check for finite observations and rewards.

| ID | Observations | Actions | Default policy interval / limit |
|---|---:|---:|---|
| `QuadrupedWBC-v0` | 54 | 25 | 10 ms (5 × 2 ms) / 1,000 steps |
| `QuadrupedWBC-v2` | 93 | 25 | Same; optional foot/body estimates, torque and truth blocks |
| `QuadrupedWBC-v3` | 105 | 25 | Same; also allows `est_leg` |
| `QuadrupedPD-v1` | 48 | 12 | 20 ms (10 × 2 ms) / timeout after step 1,000 |

The first three also run on a GPU, on flat ground, bumps and obstacle courses: see [Training](training.md#on-the-gpu).

Indices are zero-based and inclusive. In all tables the leg order is FR, FL, RR, RL
(RR/RL are also called HR/HL). Joint order in each leg is abduction, hip/thigh, knee/calf.

## Observations

| Task | Indices | Meaning |
|---|---|---|
| WBC | 0 | User's forward-speed command, before adding the policy residual |
| WBC | 1–3, 4–6, 7–9 | Body-frame linear velocity, body-frame angular velocity, roll/pitch/yaw |
| WBC | 10–21, 22–33 | Joint positions and velocities (leg-major) |
| WBC | 34–37 | Binary contact flags |
| WBC | 38–49 | XYZ foot positions relative to the base, in the body frame |
| WBC | 50–51 | Sine/cosine of 2π times the mean of the four swing phases |
| WBC | 52–53 | Estimated base height (over the estimated ground with `follow_ground`) and nominal height reference |
| v2/v3 | 54–65 | `est_foot`: stacked-solve foot reaction forces |
| v2/v3 | 66–68 | `est_body`: stacked-solve external body force |
| v2/v3 | 69–80 | `torque`: measured joint torques |
| v2/v3 | 81–92 | `true_foot`: simulator foot reactions, including lower-leg contacts |
| v3 | 93–104 | `est_leg`: separate per-leg force estimate from joint disturbances |
| WBC | next | Only with `--bump-reflex`: share of the [bump reflex](controller.md#estimation-and-control)'s 2 s left, 0 without a recent bump |
| WBC | next | Only with `--history-frames N`: N past frames, oldest first and 40 ms apart, the last one the current tick's. A frame is inputs 1–8, 10–37 and 50–51, `est_foot` and `est_body` if one is observed, the bump input if there is one, and the action that led to it |
| WBC | last 60 | Only with `--privileged-critic`, for the critic alone: the trunk's true height over the ground at 15 × 3 points from 0.4 m behind to 1.0 m ahead, its true body-frame velocity, the true foot forces |
| PD | 0–2, 3–5, 6–8 | Body linear velocity ×2, angular velocity ×0.25, projected gravity |
| PD | 9–11 | Commands: vx ×2, vy ×2, yaw rate ×0.25 (heading control) |
| PD | 12–23, 24–35 | Joint positions relative to defaults, joint velocities ×0.05 |
| PD | 36–47 | Last applied policy action |

`--obs-blocks` is a comma-separated list with no spaces (empty by default). Disabled blocks are
zero-filled; width stays fixed. Force observations are rotated into the body frame and bounded
to ±500 N per component. v2/v3 enable the disturbance observer; the stacked solve is skipped
when neither `est_foot` nor `est_body` is selected and `foot_force_source` is `per_leg`.
`--contact-flags` selects `schedule` (default), `none` (zeros), `truth` (world vertical foot
force >1 N), or `estimate` (vertical force of the `foot_force_source` estimate, 35 N on / 20 N off
by default). Tune `contact_est_on_n` / `contact_est_off_n` only with a calibration record;
`src/training/calibrate_contact.py` compares against simulator truth. PD observations
include training noise by default and are clipped to ±100.

The estimator pilot (family `01`) compares B (no extra inputs), E1 (estimated feet), E2 (estimated
feet/body), P1 (true feet), T (torque), and C0/C2/C3 (none/estimate/truth contact flags); family `04`
repeats the main force-sensing conditions across three GPU seeds on bumps. The policy catalog
records results. One seed screens conditions; it does not establish an estimator benefit. Compare
on the same build and recipe, with nominal tracking/effort as well as the push grid. Check
[policy compatibility](policies.md) before evaluating older checkpoints: some
observe the post-residual command in input 0.

## Actions

| Task | Indices | Meaning and standard scaling |
|---|---|---|
| WBC | 0, 1, 2 | Body vx/vy residuals ±0.5 m/s, yaw-rate residual ±0.3 rad/s |
| WBC | 3–14 | XYZ desired stance force per leg: horizontal ±50 N, vertical 0–250 N |
| WBC | 15–22 | XY foot placement offsets per leg, scaled by 0.5 m |
| WBC | 23 | Body-height offset ±0.05 m |
| WBC | 24 | Gait phase increment per controller tick, mapped from [-1, 1] to [0, 0.01] |
| WBC | 25 | Swing height, mapped to 0.05–0.25 m; only with `--swing-height-action` (0.10 m without) |
| WBC | 25–32 | Swing curves instead: the height of each leg, then the part of its swing, up to half, in which the foot only rises before it moves ahead (negative: it moves ahead first and only sinks at the end). Env option `swing_curve_action`, GPU trainer `--swing-curve-action` |
| PD | 0–11 | Joint offsets: default pose + 0.25 rad × action (clipped to ±100); kp=20, kd=0.5 |

WBC actions have a nominal range of [-1, 1]; their decoding is in `control/core/action.hh`.
Non-finite WBC inputs from the policy are replaced by zeros. PD uses the shared MJCF actuator
limits at the physics step rather than the leg-controller clamp (lifted in `envpool_train_rudin.toml`).

## Rewards, termination and terrain

WBC uses `exp(-penalty)` terms, except action rate, with weights in `wbc_reward.hh`:

| Term | Weight | Penalizes |
|---|---:|---|
| Forward speed | 0.25 | Error from the user command |
| Vertical speed | 0.10 | World z speed |
| Height | 0.35 | Error from nominal body height |
| Orientation | 0.15 | Quaternion difference from neutral |
| Straightness | 0.15 | Lateral displacement and speed in world coordinates |
| Angular velocity | 0.025 | Angular speed squared |
| Action rate | 0.0025 | Squared action changes; subtract linearly |
| Phase increment | 0.05 | A fast gait; zero at the slowest |
| Action magnitude | 0.05 | Large actions |
| Swing height | 0.01 | Each 10 cm the policy asks for above 5 cm; subtract linearly. Only if the policy sets it |

WBC also subtracts 1 per radian that a knee is below the lower edge of the middle 90% of
its joint range (about 0.932 rad). Unhealthy steps get −10; a nonfinite reward ends the
episode with −5. PD scores XY/yaw tracking and feet air time, with penalties for vertical
speed, roll/pitch rates, torque, joint acceleration, collisions, action rate and soft joint
limits, plus the optional squared height error. Scales in `quadruped_pd.h` are multiplied
by 0.02 s and the total is clipped at zero. PD resamples commands every 500 policy steps;
its own training pushes add up to ±1 m/s per horizontal axis at 750-step intervals.

Both tasks end on a fall: trunk contact >1 N, |roll| >0.8 rad, |pitch| >1.0 rad, or invalid
state. WBC checks the estimated position and attitude; PD checks simulator truth. Timeouts are
separate from falls.

For bumps, use `envpool_train_ramp123_rough.toml` and `--terrain-max-height 0.16` for levels
0–8 (flat to 16 cm by 2 cm). A heightfield is required. Each environment starts flat and
redraws the field around its spawn. A fall drops it a level; a timeout after traveling at least
half the commanded distance raises it a level. Passing the top draws a new level uniformly.
`info["terrain_height"]` and TensorBoard's `rollout/terrain_height_mean` show progression.

For the obstacle course, use `envpool_train_course.toml` with `--terrain-course`,
`--swing-height-action` and `--bump-reflex`. Every episode draws obstacles along +x in random
order, with 0.6 m of level ground before each. At the top level they are:

| Kind | Length | Top level |
|---|---:|---|
| Rough | 3 m | 15 × 20 cm tiles, each up to 16 cm high |
| Hill | 5 m | 20° up over 2 m, 1 m flat, down again |
| Blocks | 3 m | Overlapping blocks up to 20 cm high |
| Stairs | 4.6 m | Six 15 cm steps with 0.3 m treads, 1.6 m flat, down again |

Blocks and stairs are boxes with vertical faces; the height field spreads the faces of the rough tiles
over 5 cm.

Each robot has a level from 0 (level ground) to 8 for every kind. Crossing an obstacle lifts its
kind one level, past the top to a random one. A fall on it, or an episode that ends there with less
than half the commanded distance covered, drops its kind one level. TensorBoard shows them as
`rollout/level_<kind>_mean`; robots that never fail average 5.3. The courses of the GPU environment differ a
little, see [Training](training.md#obstacle-courses).

The config walks straight ahead at 0.3–1 m/s, uses the foot-based state estimate and turns on
[ground following](controller.md#estimation-and-control). Height, vertical speed and tilt in the
reward then count from the estimated ground.

## Training disturbances

The simulator uses a single scheduler (see [disturbance convention](evaluation.md#disturbance-convention)).
`envpool_train_v1.toml` selects additive XY velocity kicks up to 1 m/s per axis, with nominal
0.8 s between kicks. `envpool_train_course.toml` spaces the same kicks 5 s apart: two per episode,
as in Rudin et al., who push every 10 s of a 20 s episode.
The `ramp123` configs draw one of six signed directions and sample up to a common ceiling of 1, 2 or 3 m/s; the no-force probability is 0.2 and the pulse period is
1.6 s (0.2 on plus 1.4 off). Count the first kick from the gait onset, not from reset time.
The intended boundaries are 8.1 M and 24.3 M aggregate policy steps on an 85 M run. The
driver counts accumulated simulated time per environment across episodes; the TOML uses
3,320.31 s for 256 envs at 0.01 s/step. Changing steps, env count or policy interval requires
updating `external_force_ramp_total_time` and the two `external_force_ramp_fractions` in
the TOML or an overlay. The CPU launcher does not calculate them, and a process restart starts
a new curriculum clock; the GPU environment (`src/rl_env/gpu`) instead scales the ramp fractions
directly against `--ramp-steps` (default `--total-timesteps`). `envpool_train_ramp111.toml` is the
fixed 1 m/s ceiling control.

## Common errors

- **A force block is zero:** select it with `--obs-blocks` or the corresponding env keyword.
  Changing `--contact-flags` does not enable a force block.
- **A checkpoint walks differently:** check input 0, force blocks, contacts and normalization
  against the [policy record](policies.md).
- **No bumps or the wrong push units:** use the rough scene for bump levels and set both
  type and magnitudes when changing the disturbance.
