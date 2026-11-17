# Platform and simulator

All numbers in this record come from simulation. No hardware experiment was run.

## Robot

Unitree Go2 quadruped, MuJoCo model at `quadcontrol/models/go2/scene.xml`,
control model built from `quadcontrol/models/go2/go2.urdf`.

| quantity | value | source |
|---|---|---|
| joint torque limit `[abad, hip, knee]` | `[23.7, 23.7, 45.43]` N·m | `config/default/control_params.toml: max_torque` |
| commanded trunk height | 0.32 m | `control_params.toml: body_height` |
| contact friction coefficient (controller) | 0.45 | `control_params.toml: contact_mu` |
| contact friction (simulator geoms) | 0.60 | `models/go2/scene.xml` |
| gravity | `[0, 0, -9.81]` m/s² | `simulation.toml` |

The controller's friction cone uses 0.45 against the simulator's 0.60 — a
deliberate 25% margin for surface uncertainty, documented in
`control_params.toml`. It is identical for both controllers under comparison,
so it is not a confound; it is recorded because it bounds how much lateral
ground force either controller can command.

Torque limits are enforced in `src/modules/MdlLegController.cc` and are
**shared by both pipelines**. Neither controller can exceed them.

## Rates

| quantity | value |
|---|---|
| controller timestep | 0.002 s (500 Hz) |
| nominal gait period | 0.4 s (`MdlCtGaitScheduler::kDefaultPhaseDelta` = 1/200 at `controller_dt` = 0.002) |
| nominal gait half-period | 0.2 s |
| gait | trot (`cmpc_gait = 9`) |

**Recorded discrepancy.** `evaluations/core/results.py:332` declares
`half_period: float = 0.270` as the default for its mirror-pair check, which
implies a 0.54 s gait period. The configuration and the gait scheduler both
give 0.4 s, so 0.2 s is the correct half-period. This does not affect any
result in this record because the function that uses the constant
(`mirror_pair_report`) is never called anywhere in the codebase — see
`02_protocol/comparability.md`. It is noted so a reader does not take 0.270 as
authoritative.

## Initial state

Two initialisation modes appear across this record and they are **not
interchangeable**; see `02_protocol/comparability.md`.

- **nominal** (`--no-randomize-init`): the state in `envpool.toml` —
  `initial_position = [0, 0, 0.3]`, `initial_leg_joint_deg = [10, -50, 90]`,
  roll = pitch = yaw = 0.
- **randomised** (sweep default): the above plus per-episode perturbation.

Every cell in the principal result (`03_results/j50_ladder`) uses **nominal**
init. The preserved WBIC baseline in `analysis/baselines/wbic_20260907/`
uses **randomised** init, which is why its lateral J50 disagrees with the
matched measurement. That discrepancy is quantified in `04_findings/claims.md`.
