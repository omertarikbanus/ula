# Push injection

Defined in `evaluations/core/forces.py`. Delivered by `MdlSimDriver` in the
native simulator and by the same code path under EnvPool.

## Pulse

| quantity | value | source |
|---|---|---|
| target body | `go2/base_link_inertia` | `external_force_body` |
| pulse width | **0.2 s** | `forces.py:26 ON_DURATION` |
| impulse | `J = F × 0.2` N·s | |
| frame | **`body_latched_at_onset`** | `forces.py:62 DEFAULT_FRAME` |
| onset | after **3** whole gait cycles, plus a per-episode phase | `forces.py:49 ONSET_CYCLE` |
| mode | `fixed` (magnitude and direction set per cell) | |

Six directions, unit vectors in the latched body frame
(`forces.py:29-39`, `+X` forward, `+Y` **left**, `+Z` up):

```
fwd (1,0,0)   back (-1,0,0)   left (0,1,0)   right (0,-1,0)   up (0,0,1)   down (0,0,-1)
```

**Note the sign convention: `+Y` is left.** A negative measured `vy` means the
robot is moving *right*. This matters for reading the lateral asymmetry
analysis in `04_findings/claims.md`.

## Why the frame is latched at onset

`body_latched_at_onset` fixes the push direction to the robot's body frame at
the instant the pulse begins, and holds it for the pulse. The alternatives are
`world` and `body_continuous`. Latching is the right choice because yaw
wanders by up to ~0.14 rad during a run, so a world-frame "left" push would
land at a different body-relative angle in every episode, and a
`body_continuous` push would rotate with the robot as it is being pushed —
turning a disturbance into a partly self-referential input.

## Onset phase

The push lands after 3 complete gait cycles plus a per-episode phase offset
drawn from the cell's seed. In the principal ladder this produces onset times
spanning **3.562 s to 4.080 s** — a 0.518 s spread against a 0.4 s gait
period, so **the full gait cycle is sampled**. Coverage measured over the
128 episodes of one cell, by octile of the gait phase:

```
octile counts: 14, 17, 19, 16, 11, 20, 20, 11
```

This is the reason no half-period correction is needed when comparing left to
right; see `comparability.md`.

**Every cell in a given protocol draws the identical onset schedule.** Verified
by hashing the `onset_time` column of six cells spanning four directions and
both lateral sides: all give `sha1 = 67ba2363031575d4`. Consequence: episode
*i* of any two cells uses the same initial-condition/disturbance scenario and
is pushed at the same gait phase. Controllers follow controller-dependent
trajectories, so their realized pre-push states need not be identical. Cells
may still be paired by scenario ID (McNemar), not only compared marginally
(Fisher). See `statistics.md`.

## Delivery is audited, not assumed

Every force cell archives at least one applied-force trace and writes
`force_audit.json`. `core/runner.py:90-97` **refuses to run a force cell with
`--trace-runs < 1`**, including no-force controls, so that delivery — or
deliberate absence — can be verified rather than trusted.

The audit records `status`, the integrated impulse, the measured duration,
per-component min and max force, the sample period, and the active sample
count. Representative rows from the principal ladder:

| cell | commanded | integrated | duration | status |
|---|---|---|---|---|
| up 43 N·s | 215.0 N | 43.0001 N·s | 0.200 s | validated |
| up 47 N·s | 235.0 N | 46.9999 N·s | 0.200 s | validated |
| left 28 N·s | 140.0 N | — | 0.200 s | validated |
| down 96 N·s | 480.0 N | — | 0.200 s | validated |

Delivery is exact to four decimal places at every rung with a constant
0.200 s window and a constant onset. **This is what rules out a
force-injection artefact as the explanation for the baseline's non-monotone
upward curve** (`04_findings/claims.md`, N4).

The small non-zero off-axis components visible in the audit (e.g. `[1.09,
2.14, 214.99]` for a pure +Z push) are the body-frame latch: the body is not
exactly level at onset, so a body-frame axial push has small world-frame
components. This is intended.

## v1: the disturbance is a velocity kick, not a force pulse (2026-09-12)

Everything above describes the **`force`** type, which remains available and
still governs the archival results. The v1 re-run sweeps a different quantity.

| quantity | v1 value | source |
|---|---|---|
| type | **`velocity`** | `external_force_type` |
| magnitude | **Δv in m/s** (not N·s) | `external_force` read as m/s |
| delivery | one *instantaneous* kick at onset | `MdlSimDriver`, one per ON window |
| semantics | `set` — overwrites base velocity, as legged_gym does | `external_push_semantics` |
| applied force | **none**; `xfrc_applied` stays zero | |
| cell name | `<dir>_<v>mps`, e.g. `fwd_2p5mps` | `forces.ForceSpec.cell_name` |

Onset (3 whole gait cycles plus a per-episode phase), the six direction vectors,
the latched body frame and the per-cell seeding are **unchanged** — the same
scheduler drives both types, so a velocity ladder and an impulse ladder differ
only in what lands at onset.

Two consequences follow from there being no force:

- The delivered-impulse audit cannot apply. `trace.py` instead asserts that a
  velocity cell logged **no** force at all, which catches a config that
  accidentally mixes the two types.
- `info["force_applied"]` carries the applied **Δv vector in m/s** for velocity
  cells, not Newtons. The field name is retained for log compatibility;
  `cell_meta.json` records `disturbance` and `push_velocity_mps` to disambiguate.

legged_gym's `_push_robots` perturbs x/y only. The evaluation protocol sweeps six
directions, so the injector applies all three components; `up`/`down` cells would
otherwise deliver nothing and score as total survival. Training configs set
`z = 0` to stay faithful to the recipe.
