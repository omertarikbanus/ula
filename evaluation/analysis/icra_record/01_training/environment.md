# Training environment

**This file describes the residual arms (gamma5, gamma7, Delta) only.** The
end-to-end RL arm is a separate environment and a separate recipe; see
`rudin_recipe.md`.

EnvPool C++ vectorised MuJoCo, environment id `QuadrupedWBC-v0`
(`envpool/envpool/mujoco/gym/quadruped_wbc.h`). The environment wraps the Go2
quadruped and the WBIC pipeline. A paper must not describe this as a humanoid
task.

**Renamed since the measurements were taken.** Every result in this record was
produced under the former id `Humanoid-v4` in `humanoid.h` — a name inherited
from the upstream EnvPool humanoid task, which is why `cell_meta.json` files and
older documents still carry it. The 2026-09-11 rename made the ids descriptive
and split the tasks: `QuadrupedWBC-v0` is the 54-observation residual
environment (Gamma), `QuadrupedWBC-v1` the 61-observation privileged-critic one
(Delta), and `QuadrupedPD-v1` the joint-PD environment of the Rudin arm. The
rename changed names, not dynamics.

## Episode

| quantity | value |
|---|---|
| `max_episode_steps` | 1000 |
| health condition | `0.20 < z < 0.75` (`healthy_z_min/max`) |
| `terminate_when_unhealthy` | `true` (training) |
| reward on unhealthy step | `-10.0` |
| initial height noise | 0.03 m (`initial_height_noise`) |

`terminate_when_unhealthy` is a config knob, not a constant. It is `true`
during training and for the standard evaluation, and is overridden to `false`
for the failure-shape experiment (`03_results/failure_shape/`). This
override is what makes it possible to observe what happens *after* a policy
leaves the band; without it the episode ends at the boundary and recoveries
are indistinguishable from falls. See `02_protocol/comparability.md`.

## Command distribution

Sampled per episode reset (`envpool_train_Gamma5.toml`, `[rl_command_source]`):

| quantity | range |
|---|---|
| base vx | `[0.0, 1.0]` m/s around a 0.8 base |
| base vy | `[-0.2, 0.2]` m/s |
| base yaw rate | `[-0.2, 0.2]` rad/s |

The randomised vx range matters: a *fixed* high command was the infeasibility
that stalled an earlier from-scratch run at episode length ≈ 130 steps. This
is recorded in the config header and is a real, load-bearing detail of why
this training recipe works and an earlier one did not.

## Disturbance injection during training

Pushes are applied to `go2/base_link_inertia` throughout training — this is
how push recovery is learned, since nothing in the reward references the push.

| quantity | Gamma5 value | note |
|---|---|---|
| `external_force_on_duration` | 0.2 s | |
| `external_force_off_duration` | 0.6 s | one pulse per 0.8 s = 2 gait cycles |
| `external_force_max` | `[100, 100, 100]` N | = **20 N·s per axis** at 0.2 s |
| `external_force_mode` | `random` | |
| `external_force_curriculum_enable` | `false` (Gamma5) | see below |

**The pulse cadence was doubled relative to earlier generations** (one per
0.5 s of force-on opportunity instead of one per 1.0 s). The stated reason is
that long rest intervals let a policy earn reward by going passive between
pulses — an earlier generation's history records "pulses with rest… taught the
policy to go soft under a push".

**The 20 N·s/axis training ceiling is far below the impulses at which the
policies are evaluated.** Evaluation reaches 46 N·s laterally, 64 N·s forward
and 122 N·s downward. The measured baseline J50 runs from ~21 N·s (lateral) to
~92 N·s (down), so a uniform ceiling is necessarily either too weak on one
axis or past the cliff on another; 20 N·s was chosen to sit at or just under
the lateral cliff so essentially the whole draw range is learnable from a
random initialisation. **The evaluation therefore tests substantial
extrapolation beyond the training distribution**, most extremely downward.
This is a genuine strength of the result and should be stated, not hidden.

**The training ceiling is uniform across axes by deliberate choice.** A
per-axis tilt would bake the currently measured asymmetry in as a training
bias. Recorded because it is directly relevant to the lateral-asymmetry
question in `04_findings/claims.md`.

**Curriculum is off in Gamma5 because it cannot be done per-axis.** One scalar
scale drives all three axes in `MdlSimDriver`, so every axis gain is paid for
by another; three independent scales would require a code change. The Gamma7
run works around this with an external block-wise ramp instead — see `runs.md`.
