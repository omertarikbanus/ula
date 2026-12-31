# Paper protocol

The rules for comparing the three methods: same robot, same pushes, same scoring. See
[Evaluation](evaluation.md) for the commands that collect and plot a sweep. Reported numbers come
from the raw summaries and the seed-level data, not from the plots.

The contribution is a learned residual in task space, on top of an explicit gait scheduler, footstep
planner and whole-body controller (WBIC).

## The three methods

| Key / stored tag | Label | Method |
|---|---|---|
| `kim` / `wbic` | Kim et al. | Convex MPC, footstep planning and WBIC (no learned policy) |
| `rudin` / `rl_rudin` | Rudin et al. | 12-action PPO → fixed joint PD at 50 Hz |
| `ours` / `rl_ours` | Ours | 25-action PPO at 100 Hz → gait/planner/WBIC at 500 Hz |

**Ours** is the Epsilon recipe in [Training](training.md): seeds 0–2, 85 M interactions each, 54
observations, additive pushes in six directions. The push schedule those policies really saw differs
from the current config; see [Policies](policies.md#families).

**Rudin** is trained in the two stages described in [Training](training.md#pd-baseline), the second
with a height penalty. At 4,096 envs × 24 steps per iteration that is 147.456 M + 49.152 M = 196.608 M
interactions per seed; state this full budget when comparing training efficiency. The official
checkpoints are `model_500.pt` in `rudin_add_height/v1_seed{1,2,3}`. They walk at a height of 0.304,
0.298 and 0.286 m; the model-based methods aim for 0.32 m.

**Kim** must be measured again on the current build: it has its own footstep clamp, but it shares the
WBIC, and the WBIC's knee limit has changed.

## Push grid

- Every method gets the same Go2 plant, torque limits, friction, initialization and survival rule,
  and additive pushes latched to the body frame, starting after three gait cycles.
- Six directions, 0.5–5.0 m/s in steps of 0.5 m/s, 100 episodes per direction, magnitude and
  training seed.
- Report the survival curves first, the c50 per direction second (the push that half of the episodes
  survive) and the average over the fixed grid third.
- The independent unit is the trained policy. Three policies with 100 episodes each are three samples,
  not 300.
- Use one completed checkpoint per training seed for all directions. Archive the checkpoint,
  normalizer, manifest, revisions, resolved configs, binary hash and raw cells.

## Nominal walking

A separate trial without pushes at 0.7 m/s forward (the sweep's default is 0.8 m/s). It measures
tracking, torque and torque rate, energy and mechanical cost of transport. Survival alone does not
show that robustness came without a cost.

For training efficiency report interactions, wall-clock time, and the CPU, core and thread counts.

## Do not mix

- Velocity pushes (m/s, c50) and force pulses (N·s, J50).
- The fixed grid and adaptive ladders that stop at zero survival.
- Runs with different scoring rules or different plants.

Training rates and training pushes may differ between the methods.

## Still undecided

- How the 100 episodes of a cell are divided over evaluation seeds 100–115. The sweep command with
  `--seed 100` uses a single base seed; it is not that division.
- Which completed checkpoint and normalizer stand for each Epsilon seed.
- Nominal walking: the small sideways and turning commands, the duration, the number of trials, the
  start states and seeds, and the criterion for "no worse".
- How to judge the recovery of Rudin: in the current build its policy walks with the trunk tilted by
  0.18 rad, more than the recovery criterion allows, so it counts as not recovered even without a push.
- Whether to measure training time again on matched hardware.
- The architecture figure: all three methods side by side, or ours in detail. The thesis figure still
  shows 46 inputs and 24 actions instead of 54 and 25.

## Numbers so far

| Grid survival, 60 cells | MuJoCo 3.11/Bazel check, n=10 per cell | Paper, n=100 |
|---|---:|---:|
| Ours, seeds 0–2 | 79.56 ± 1.77% | 77.29 ± 1.15% |
| Rudin, seeds 1–3 | 54.06 ± 5.83% | 54.01 ± 5.55% |
| Kim | 49.33% | 50.35% |

The left column checks the current simulator build with 10 episodes per cell; it is not a new
controlled result. In that check the c50 from Kim to Ours goes from 2.50 to 4.25 m/s for pushes to the
left and from 2.30 to 4.17 to the right (paper: 2.26 to 4.19 and 1.96 to 3.80).

With evaluation seed 100, Epsilon s0 scores 77.4% with the build it was trained on, 76.3% on the MuJoCo
3.11/Bazel build, and 77.0% if it is trained again there; the push to the left loses most (81.9, 70.4 and
76.1%). The cause was not isolated.

Against the thesis: for force pulses of 4–72 N·s, Kim's J50 intervals overlap in five directions (for
example forward, 44.0 and 43.3 N·s). Backward differs (61.5 and 49.2 N·s), with a different controller
and height-band scoring. In nominal walking Kim reaches 0.76 m/s at a cost of transport of 0.45
(thesis 0.81 m/s and 0.41), and Ours has 0.97 (paper 0.95). The thesis checkpoint has 46 inputs and
does not fit this interface.
