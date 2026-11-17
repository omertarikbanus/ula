# MPC+WBIC lateral-push investigation

## Scope

This note records the lateral-push observations made with the native MPC+WBIC
pipeline. RL was not active in these runs.

The recorded pushes were applied to `go2/base_link_inertia` in the **world
frame**, with the evaluation labels:

- left: `+Y`
- right: `-Y`

This is important: these recordings do not test body-frame lateral pushes.

Two controller variants were compared:

- **Legacy:** the tested Cheetah-Software lateral placement expression includes
  `vy * 0.5 * stance_time * dtMPC`.
- **Post-change ablation:** `dtMPC` is removed from that term. This is an
  unmerged controller modification, not an established correction to legacy
  code and not proof of the original asymmetry's cause.

## Test setup

Each force was a single rectangular pulse. Impulse was held constant when pulse
duration changed:

| Impulse | 0.2 s pulse | 0.1 s pulse |
|---:|---:|---:|
| 8 N·s | 40 N | 80 N |
| 16 N·s | 80 N | 160 N |
| 32 N·s | 160 N | 320 N |

The logs confirm 200 active samples for each 0.2 s pulse and 100 active samples
for each 0.1 s pulse at the 1 kHz simulator rate. Every native recording is
1280x720 at 100 fps with force visualization and camera tracking enabled.

Survival was evaluated for 5.5 s after force onset using the existing body-height
band of 0.20--0.75 m. Each archived CSV preserves the complete log: approximately
12,000 samples, 587 columns, and 213 `MdlWBIC_*` columns.

## Main results

### Legacy controller at 8 N·s

Shortening the pulse from 0.2 s to 0.1 s preserved all four matched outcome
classes:

| Direction | Onset | 0.2 s pulse | 0.1 s pulse |
|---|---:|---:|---:|
| Left (`+Y`) | 2.579 s | fail at 0.579 s | fail at 0.601 s |
| Left (`+Y`) | 3.929 s | survive 5.5 s | survive 5.5 s |
| Right (`-Y`) | 2.579 s | survive 5.5 s | survive 5.5 s |
| Right (`-Y`) | 3.929 s | fail at 0.662 s | fail at 0.888 s |

Therefore, the 0.2 s pulse duration was visually long, but it does not explain
the direction-dependent success/failure classification in these matched legacy
cases. Pulse duration does alter the transient trajectory and failure timing.

### Post-change ablation at 8 N·s

All four matched cases survived for both pulse durations:

| Direction | Onset | 0.2 s pulse | 0.1 s pulse |
|---|---:|---:|---:|
| Left (`+Y`) | 2.579 s | survive | survive |
| Left (`+Y`) | 3.929 s | survive | survive |
| Right (`-Y`) | 2.579 s | survive | survive |
| Right (`-Y`) | 3.929 s | survive | survive |

This is consistent with the earlier 25-run-per-direction post-change ablation,
which survived 25/25 left and 25/25 right at 8 N·s with 0.2 s pulses. It shows a
large change in lateral recovery margin, but the comparison is not sufficient to
identify the legacy term as a bug or as the sole cause of asymmetry.

### Higher-impulse post-change failures

Matched-impulse failures were recorded at the following tested points:

| Direction | Impulse | 0.2 s pulse | 0.1 s pulse |
|---|---:|---:|---:|
| Left (`+Y`) | 32 N·s | fail at 0.990 s | fail at 0.711 s |
| Right (`-Y`) | 16 N·s | fail at 0.768 s | fail at 1.355 s |

For the 0.2 s pulse, the left side additionally survived the tested 16 N·s and
24 N·s cases. These isolated tests do not establish complete or statistically
estimated failure thresholds. They do show that pulse shape can materially
change the recovery trajectory even when impulse is identical.

## Relation to the original 100-run asymmetry

The original world-frame 8 N·s evaluation produced:

- left: 24/100 survived
- right: 40/100 survived
- paired outcomes: 36 both failed, 24 left-only survived, 40 right-only
  survived, and 0 both survived
- exact paired McNemar p-value: approximately 0.060

The aggregate rates hide a strong onset dependence. The preferred direction
reversed across onset windows:

| Onset window | Left survival | Right survival |
|---|---:|---:|
| 2.27--2.81 s | 0/18 | 15/18 |
| 2.81--3.35 s | 0/27 | 24/27 |
| 3.35--3.89 s | 0/22 | 1/22 |
| 3.89--4.43 s | 24/33 | 0/33 |

The matched native recordings reproduce this reversal: at 2.579 s the right
case survives and the left fails; at 3.929 s the left survives and the right
fails. This supports a gait-phase/pre-push-state interpretation more strongly
than a single fixed directional bias.

## Interpretation

The evidence currently supports the following bounded conclusions:

1. The observed 0.2 s pulse looked long, and 0.1 s is a clearer impact-like
   disturbance. Holding impulse fixed, however, does not remove the matched
   legacy asymmetry.
2. The legacy controller has low and phase-dependent lateral recovery margin at
   8 N·s. Poorly tuned model-based lateral control remains a plausible
   explanation.
3. Direction preference reverses with onset/gait phase. A static left/right
   implementation error alone would not naturally explain that reversal.
4. Removing `dtMPC` substantially changes the controller and improves the tested
   8 N·s cases, but this ablation must not be presented as a proven bug fix.
5. The tests here use world-frame pushes, while the intended final protocol is
   body-frame `+Y/-Y`. That protocol difference must be resolved before drawing
   final controller-comparison conclusions.

Angle traces can jump near `+/-pi` because roll is wrapped; those plot
discontinuities are representation changes, not instantaneous physical jumps.

## Comparison plots

- [Applied force: 0.2 s versus 0.1 s](mpc_wbic_pulse_duration_comparison/01_force_pulse_8Ns.png)
- [Legacy 8 N·s outcomes](mpc_wbic_pulse_duration_comparison/02_legacy_8Ns_outcomes.png)
- [Post-change 8 N·s outcomes](mpc_wbic_pulse_duration_comparison/03_postchange_8Ns_outcomes.png)
- [Legacy left response](mpc_wbic_pulse_duration_comparison/04_legacy_left_response.png)
- [Legacy right response](mpc_wbic_pulse_duration_comparison/05_legacy_right_response.png)
- [Post-change left response](mpc_wbic_pulse_duration_comparison/06_postchange_left_response.png)
- [Post-change right response](mpc_wbic_pulse_duration_comparison/07_postchange_right_response.png)
- [Post-change higher-impulse failures](mpc_wbic_pulse_duration_comparison/08_postchange_high_impulse_failures.png)

Native videos and full logs are retained as local, ignored experiment artifacts
under `evaluations/analysis/_archive/mpc_wbic_native_videos/` for 0.2 s and
`evaluations/analysis/_archive/mpc_wbic_native_videos_0p1s/` for 0.1 s. They are not part
of the proposed Git commit because together they occupy approximately 1.6 GB.

## Recommended next experiment

Use the 0.1 s pulse for a new paired sweep with `body_latched_at_onset`, exact
left/right onset pairing, and enough onsets to cover complete gait cycles. Sweep
impulse rather than peak force and bracket both controllers' transition regions.
This would separate frame effects, gait-phase effects, and recovery-margin
changes without treating the current ablation as a settled fix.
