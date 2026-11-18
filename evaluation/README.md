# evaluation/ — quadruped disturbance-recovery harness

The authoritative paper definition is
`../docs/controller/docs/ICRA_PAPER_REFERENCE.md`. This file
documents how to execute and audit it.

There is one entrypoint, one base config per pipeline, and no persistent
per-cell TOML files. Disturbance parameters are injected at runtime. The current
paper protocol uses an instantaneous additive base-velocity change measured in
m/s; the older force-pulse mode remains available for historical reproduction
only.

## Controllers

The study has exactly **three methods**. Internal training-run names do not add
paper arms. All three keys and labels are registered in `core/controllers.py`.

| key | results tag | legend label | method |
|-----|-------------|--------------|--------|
| `kim` | `wbic` | **Kim et al.** | MPC+WBIC: convex MPC tracked by whole-body impulse control. Host native `bin/simulation`, no model. Derived from MIT Cheetah Software (`../docs/controller/docs/ARCHITECTURE.md`). arXiv:1909.06586. |
| `rudin` | `rl_rudin` | **Rudin et al.** | End-to-end PPO emitting 12 joint-position targets to fixed joint PD at 50 Hz. The official three-seed artifacts are `rudin_add_height/v1_seed{1,2,3}/model_500.pt` under the old workspace's `envpool/data/` (or under this repo's `data/` if copied there); pass one explicitly with `--rl-model-rudin`. |
| `ours` | `rl_ours` | **Ours** | Hierarchical residual learning: the policy modifies body commands, stance forces, footsteps, body height, and gait cadence while gait scheduling, footstep planning, and WBIC remain in the execution stack. Pass the selected seed/checkpoint explicitly with `--rl-model-ours`. |

Legend labels are first-author-or-"Ours" — short enough for a figure legend and
directly mappable to the bibliography; the method description belongs in the
table caption, not the legend. The on-disk tag `wbic` is deliberately **not**
renamed: the saved baseline directory and every existing sweep use it, and
`j50.py` finds them by name. Tag is storage, label is presentation.


The baseline in the analysis record (`icra_record/`, `baselines/wbic_20260907/`)
belongs to the superseded force-pulse study.
It cannot be copied into a current velocity-change comparison. Final paper
runs must collect Kim on the same fixed velocity ladder, plant, protocol, and
evaluation-seed schedule as the two learned methods.

`core/controllers.py` retains legacy single-checkpoint defaults for interactive
and historical scripts. Those defaults do not define the paper artifacts.
Always pass the exact learned checkpoint in a paper run.

RL controllers run in the `ula-dev` container.

### Retired arms — do not use in new figures

`X` (`260728_torque45_X_forceon`) and `Y` (`260728_torque45_Y_forceoff`) are
**out of use**, along with `Z`, `Z2`, `Beta`, `Beta2` and `Beta3`. Their
checkpoints predate Gamma1, which changed the shared observation and action
dimensions (46→54, 24→25) for the whole envpool build, so `VecNormalize.load()`
throws a shape mismatch on them today. Their published numbers stand as
historical record only. The models are archived under `envpool/data/_archive/` in the old workspace
(`~/quadruped_ws`).

The **Delta** line (asymmetric privileged critic, 61-dim observation) is
**work in progress** and is not an arm in this paper.

For ad hoc or in-progress checkpoints that don't warrant a registry entry,
pass `--rl-model-<key> <path>` (see `run.py sweep --help`) to point an existing
RL key at any model. This is how Gamma3 and Gamma4 were evaluated; their J50
results appear under the overridden key's tag, not a `Gamma3`/`Gamma4` tag.


## Where evaluation data lives

No evaluation output is tracked in this repository. Both roots are defined once,
in `core/results.py`, and each can be moved with an environment variable:

| variable | default | contents |
|---|---|---|
| `ULA_EVAL_RESULTS` | `data/evaluation/results` | episodes: `<test>/<tag>/<cell>/summary.csv`, traces, `cell_meta.json` |
| `ULA_EVAL_ANALYSIS` | `data/evaluation/analysis` | tables and figures: `journal_*_*.csv`, `j50_table.*`, `fig_*`, `master_j50.csv` |

Both defaults sit in the gitignored `data/` tree, relative to the repository
root (`/app/data/...` in the container, which mounts the repository at `/app`).
A **relative** value in either variable is resolved against the repository root
too, not against the current working directory, so `ULA_EVAL_RESULTS=data/foo`
means the same tree from anywhere; only an absolute value is taken as given.

The ICRA/analysis record and the old sweep outputs live in the old workspace
(`~/quadruped_ws/quadcontrol/evaluations/{results,analysis}`) and are read in
place — nothing needs copying. Read the archived sweeps there and let new
figures land in the gitignored `data/` tree:

```bash
export ULA_EVAL_RESULTS=~/quadruped_ws/quadcontrol/evaluations/results
python3 evaluation/j50.py --run 20260909_j50_ladder   # writes data/evaluation/analysis/
```

Point `ULA_EVAL_ANALYSIS` at the old workspace only for scripts that *read* it:
the ICRA record consistency test and the `baselines/wbic_20260907/j50.csv`
baseline used by `checkpoint_screen.py` and `final_eval.py`.

`ULA_EVAL_RESULTS` must stay inside the repository when RL cells are evaluated:
those run in `ula-dev`, which only sees `/app`, so a root outside the mount is
rejected with an error rather than written somewhere else. WBIC cells and all
post-processing (plots, tables, J50) run on the host and accept any path.

## How force injection works (the key design point)

- **WBIC** already supports runtime override: `sim.sh -c "<toml>"` appends a
  `[simulation]` block that wins over `simulation.toml`. No per-cell file.
- **RL** (EnvPool runtime) has *no* `-c` mechanism, so the harness writes a tiny
  stub inside `config/robots/sim/` that reuses the include-then-override idiom
  `envpool.toml` already uses:
  ```toml
  %include envpool.toml
  [simulation]
  external_force_mode = "fixed"
  external_force_body = "go2/base_link_inertia"
  external_force_frame = "world"
  external_force = [fx, fy, fz]
  external_force_on_duration = 0.2
  external_force_off_duration = 100.0
  ```
  Only the force keys are overridden; everything else stays at the default.

Both are built from one `ForceSpec` in `core/forces.py`.

`external_force_frame` accepts three explicit values:

- `world`: the configured XYZ vector is already in MuJoCo world coordinates.
  This is the default, preserving previous evaluations.
- `body_latched_at_onset`: the configured vector is rotated by the body's full
  3-D orientation once at push onset, then that world vector is held fixed for
  the pulse.
- `body_continuous`: the configured vector is rotated into world coordinates at
  every simulation step, so it follows the body throughout the pulse.

The target body is `go2/base_link_inertia`. Each archived trace contains
`MdlSimDriver_external_force_applied_world[0..2]`, making the actual world-space
force auditable even for either body-frame mode. `cell_meta.json` records the
configured frame, seed, target body, and exact controller/model artifact hashes.
Every enabled force-pulse cell requires at least one archived trace;
`force_audit.json` verifies magnitude, duration, frame behavior, and integrated
impulse. Velocity-change cells have no force to integrate, so their audit
compares the logged peak disturbance (`MdlSimDriver_external_force_applied_world`,
read as m/s in this mode) against the requested kick, and records the requested
and delivered delta-v; it does not assert "no force leaked". Only a disabled
(`noforce`) cell asserts that the applied force stayed zero.

## Disturbance convention

Two disturbance types share one scheduler, selected by `external_force_type`.
Onset, direction, frame, cardinal sampling and seeding are **identical** between
them; only what happens at the moment of onset differs.

**`velocity` (current paper protocol).** One *instantaneous* base-velocity
change, adapted from legged_gym's `_push_robots`. The sweep axis is **delta-v
(m/s)**; cells are named
`<dir>_<v>mps` (e.g. `fwd_2p5mps`). `on_duration` only schedules the window; it
is not a divisor. No force is applied, so `xfrc_applied` stays zero for the whole
episode and the force-integral audit in `trace.py` is replaced by a check that
the logged peak disturbance equals the requested kick. All three components are applied, so
the `up`/`down` directions work even though legged_gym's own push is x/y only.
`--push-semantics add` (the default since 2026-09-13) superposes a true
delta-v on the current motion, so the ladder's label is the disturbance.
Training uses `add` too (`envpool_train_v1.toml`, and the PD arm's
`_push_robots` port), so a push means the same thing on both sides.
`set` overwrites base x/y/z velocity (legged_gym's `_push_robots`); it is
faithful to the source operation but wrong for the current evaluation ladder,
because the
delivered delta-v then depends on the robot's own speed and direction --- a
`fwd 0.5` cell brakes a robot walking at 0.78 m/s, and lateral or vertical
cells zero its forward momentum. `add` superposes the kick on the commanded
gait.

```bash
python3 run.py sweep --controllers kim,ours --disturbance velocity \
    --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0   # m/s
```

The final grid is fixed at 0.5--5.0 m/s in 0.5 m/s increments for every
controller and direction. Evaluation seed identifiers are 100--115 inclusive;
their allocation within the required n=100 episodes per cell is still open and
must be frozen before collection.

**`force` (legacy).** A **single 0.2 s pulse**. The sweep axis is **impulse J
(N·s)**; the applied peak force is `F = J / 0.2 = 5·J` N. Cells are `<dir>_<J>Ns`.

The direction vector is interpreted in the frame selected by `--force-frame` for
both types.

> **Unit hazard.** `external_force`/`external_force_max` are read as **m/s** under
> `velocity` and **N** under `force`. Seven training configs `%include`
> `envpool.toml` and override the magnitude in Newtons, so the base config keeps
> `external_force_type = "force"` and velocity is opted into per config
> (`envpool_train_v1.toml`). `MdlSimDriver` additionally refuses a velocity
> magnitude above 20 m/s (`kMaxPlausiblePushMps = 20.0`) rather than training
> against nonsense.

## Survival rule: intended protocol versus current code

The final paper definition is base height within `[0.20, 0.75]` m for the full
5.5 s post-disturbance window. The implementation is not yet aligned: current
truth-enabled logs and the vectorized RL path label a base-contact/attitude rule
as `common_fall_v1`, while only legacy logs use the height band. This is a
blocking item in `../docs/controller/docs/OPEN_ITEMS.md`. Do not collect final cells or treat
existing `common_fall_v1` metadata as proof of the height-band rule until the
native, serial-RL, and vectorized-RL paths have been made identical and tested.

## Onset is a gait phase, not a time

**Changed 2026-09-07.** For Kim and the proposed controller, onset is a **gait
phase** in [0, 1), latched when the active scheduler's normalized phase crosses
the target—not a time drawn from a window. The Rudin controller has no gait
scheduler; `_rl_eval.py` supplies a 0.4 s phase-like clock solely to distribute
evaluation onsets. That clock is neither observed nor consumed by its policy.

Config keys on `MdlSimDriver`:

- `external_force_onset_phase` — the target phase in [0, 1). A negative value
  means "draw U(0, 1) per episode from the force RNG".
- `external_force_onset_cycle` — whole gait cycles to skip before the push may
  land. `ONSET_CYCLE` is 3 for training.

**Why this is the right unit.** Under RL the gait period is a *policy output*
(`MdlRLCommandSource::setPolicyPhaseDelta`, bounded to 2× default), not a robot
constant. That is the real reason the old per-controller periods had to be
re-measured for every checkpoint; a fixed time window could never map to a fixed
phase distribution for a learned gait. The re-measure-per-policy gotcha is now
structurally gone.

**Deleted along with the time window:** `external_force_onset_min` / `_max`
(also removed from `envpool.toml`, `simulation.toml` and
`envpool_train_Z_verify.toml`; `MdlSimDriver` never reads them),
`forces.ONSET_START` / `ONSET_SPAN` / `onset_window()` / `MIRROR_SHIFT_CYCLES`,
every `controllers.GAIT_PERIOD_*`, and `--rl-gait-period-X`. If you find a
reference to any of them, it is stale.

**Both pipelines measure the same quantity**, off the full-cycle phase:
`MdlCtGaitScheduler::gaitSchedule().gait_phase` under RL,
`OffsetDurationGait::_phase` under WBIC via `Gait::getPhase()` →
`ConvexMPCLocomotion::gait_phase` → `MdlConvexMPC::gaitPhase()`.

⚠️ **Do not use contact or stance state for this.** `MdlConvexMPC`'s published
`contact_state` is a hard 0/1 flag, so every target phase crosses at the same
instant and the onset never varies; the stance-only variants compress coverage
to a fraction of the cycle. Measured at n=12, down 40 N·s: binary → 0 %
variation, stance-only → 4–12 % coverage, full-cycle phase → WBIC 72 %,
RL ~100 %.

⚠️ **The `rows[0]` trap.** The onset log column reads 0 until the crossing
latches it, so anything reading the first row gets 0. This bit three separate
call sites. The latch must also run *before* the `_external_force_enable` gate,
or no-force control cells never latch and get scored over a different window
than the cells they are compared against.

**Open risk:** a policy driving `phase_delta` to its 2× ceiling reaches the
skipped cycles in half the wall time, which can place the onset inside the
start-up transient. Measure the realised onset per policy.

## Left/right pairing is a mirror, not a repeat

A trot maps onto itself under a left/right mirror combined with a half-period
phase shift. At a fixed *instant* a left and a right push hit legs in opposite
phases, so pairing them at the same onset time would measure a phase difference
rather than a directional one.

**Since onset became a gait phase, pairing is free.** Left and right cells share
a seed, so they draw the same phase and reach the same pre-push state — no T/2
shift is applied or needed. Verified: `valid=True`, 0 mismatches, identical
onsets on both sides.

The sweep writes `mirror_pair_left_right_<mag><unit>.json` (e.g.
`..._2p5mps.json`) via `results.prepush_pair_report`, which requires **exact
equality** of the left and right pre-push state for every pair (same onset,
row count, fingerprint hash and pre-push scalars). The report includes paired
outcome counts, Wilson intervals, and an exact McNemar test.
The earlier negated-state check with tolerances (`mirror_pair_report`) was
removed: nothing called it.


## Per-run randomization

`MdlSimDriver`'s only RNG is the force-onset draw and the RL runtime's `Reset()`
is deliberately deterministic, so without help every run of a cell replays one
trajectory. `initstate.py` adds a per-run, mirror-symmetric perturbation; use
`--no-randomize-init` to disable it.

Two caveats are measured and documented in that module:

- Initial-pose jitter is **washed out** by the limit cycle within ~5 s (two
  seeds agree to 4e-4 m/s at push time). The persistent variation comes from a
  longitudinal commanded-speed jitter, which shifts the limit cycle itself.
  WBIC and RL read that command from different config sections.
- A settled gait still has essentially one free variable at push time — gait
  phase — which the onset draw already samples. Read the run count as a sample
  over (phase, speed), not as N independent episodes.

## Journal metrics (no plotting required)

Every newly evaluated episode also records command-relative body tracking and
actual simulator-side joint effort over the common post-onset score window.
The required raw channels already exist in the simulator log; no controller or
training configuration changes are needed.

Tracking fields include XYZ position and roll/pitch/yaw RMSE, integrated
absolute error, peak and terminal error norms, and combined settling time.
Settling means that XYZ errors remain within `[0.05, 0.05, 0.03]` m and every
orientation error remains within 5 degrees through the rest of the score
window. Angular errors use wrapped differences.

Effort fields include overall and joint-group RMS/peak torque, 95th-percentile
absolute torque, torque rate, fraction at 99 % of the per-joint torque clamp
(`metrics.TORQUE_LIMIT_NM = [23.7, 23.7, 45.43]` N·m for [abad, hip, knee],
matching `control_params.toml`),
mechanical power, energy, horizontal displacement, and positive/absolute
mechanical cost of transport. The active Go2 inertial mass is 15.017 kg.
Mechanical CoT is

`integral(sum(abs(tau_i * qdot_i))) / (mass * gravity * displacement)`.

It is not an electrical or battery-energy estimate. Report CoT from `noforce`
cells. For disturbance cells, `run.py analyse` derives recovery energy by
subtracting the matched controller's mean noforce power over the same duration.

Generate tidy, non-graphical paper tables with:

```bash
python3 run.py analyse --run <results-folder> --expected-runs 100 \
    --draws 2000 --seed 0
```

This writes `journal_episode_metrics.csv`, `journal_metrics_long.csv`, and
`journal_protocol.json` under `$ULA_EVAL_ANALYSIS/<results-folder>/`. Survival
receives a Wilson interval; continuous metrics receive a seeded episode-bootstrap
interval for the mean. Incomplete cells and controller-unmatched cells are
excluded and listed in the protocol JSON. Existing summaries are not
retroactively populated with the new fields; collect new episodes to obtain
tracking, torque, power, energy, and CoT values.

For RL this costs one process per episode (12.2 s/episode against 6.8 s on the
shared-env path): rebuilding the env leaks LogServer sockets and the runtime
aborts after ~13 rebuilds in a single process.

**RL tracking now has controller-specific command sources.** Kim uses
`MdlConvexMPC_mpc_body_*_cmd`; the proposed controller uses the equivalent
`MdlRLLocomotionState_rl_body_*_cmd` values sent to WBIC; Rudin uses
`MdlRLJointPD_cmd_vel` with its nominal pose/orientation reference. Older
archives collected before these channels were published remain NaN and cannot
be repaired retrospectively. Before the final campaign, run a full-log smoke
for all three controllers and assert that every required tracking, torque,
power, energy, and CoT field is finite. `--survival-only` cannot perform this
check because it deliberately omits the full trace.

## Publication figures

Four figure scripts share one style module, `core/pubstyle.py` — colors,
markers, dash patterns, rcParams (serif, embedded TrueType glyphs in PDF/PS
output so IEEE/Elsevier/Springer figure checks don't reject it), and a
`savefig()` that writes matched `.pdf`+`.png` pairs. Categorical colors are the
dataviz-skill reference palette (`references/palette.md`), checked with its
`validate_palette.js`: slots 1-3 (now the kim/rudin/ours three-way comparison,
which reuses the same validated colour slots) pass the
strict all-pairs CVD check in both light and dark mode; any 4th/5th series
(Z/Z2 ablations) always carries a distinct marker + dash on top of its color so
identity never depends on hue alone.

Run these from `evaluation/` (or prefix the scripts with `evaluation/`):

```bash
python3 plot.py --test <run>              # fig3_survival_{curves,heatmap,overall}
python3 j50.py --run <run>                # fig_survival_curves, fig_j50 (dose-response)
python3 journal_plots.py --run <run> \    # fig_tracking, fig_effort,
    --direction fwd --controllers wbic rl_ours   # fig_recovery_traces
```

`journal_plots.py` figures:

- `fig_tracking` / `fig_effort` read `journal_metrics_long.csv` (the
  `run.py analyse` output above). If a figure's metrics are all-NaN in that
  file — true of every run collected before the metrics upgrade, see "Journal
  metrics" above and the RL gap note — the figure is **skipped with a printed
  reason and no file is written**, never drawn empty or with placeholder
  numbers.
- `fig_recovery_traces` reads the always-archived per-episode `trace_run*.csv`
  files directly, so it works on any run, old or new. It plots actual
  height/roll/pitch (all controllers) with a commanded overlay for WBIC only
  — RL has no commanded channel to overlay (see the gap note above). Pick
  impulse tiers with `--impulses 8:Low 16:"Near J50" 36:Beyond` (magnitude:label).
- The survival heatmap in `plot.py` uses a single-hue sequential blue ramp,
  not a red-yellow-green colormap — a red/green diverging cmap on a plain
  0–100% magnitude (no meaningful "neutral" midpoint) is both a
  dataviz-anti-pattern and unreadable to red-green colorblind readers, which
  matters more than usual on a chart about push-recovery *failure*.

## Usage (run from the HOST)

The commands below are written as `run.py ...`: `cd evaluation/` first, or
prefix them with `evaluation/` when running from the repository root.

```bash

# Development-only range finder. Do not combine its adaptive grid with final
# controller comparisons.
python3 run.py probe --controllers kim,ours --disturbance velocity

# Final-style shape for ONE controller artifact. The grid is frozen, but do not
# launch final collection until the documented mapping of seed identifiers
# 100--115 into 100 episodes has been decided.
python3 run.py sweep --controllers ours --disturbance velocity \
    --push-semantics add --force-frame body_latched_at_onset \
    --dirs fwd,back,left,right,up,down \
    --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0 \
    --runs 100 --seed <SEED_MAPPING_PENDING> --survival-only \
    --rl-model-ours <path-to-checkpoint>/<RUN>/<CHECKPOINT>.zip \
    --run-dir <RUN_AND_EVALUATION_SEED>

# Ablation (impulse vs sustained force):
python3 run.py ablation --controller ours --feature pulse

# Parameter scan (survival vs a single force param):
python3 run.py inspect --controller ours --param on_duration --range 0.05,0.4,8

# Render the three comparison figures; controllers are detected from the run:
python3 run.py plot          # or: python3 plot.py

# Emit journal metric CSV tables without plotting:
python3 run.py analyse --run <results-folder> --expected-runs 100
```

**Never run ordinary WBIC and RL concurrently** — both bind LogServer UDP 5500. `run.py`
runs the requested controllers serially and holds the shared nonblocking
`src/controller/data/current/.simulator.lock` for every simulator-using command.
This prevents a final evaluation, another evaluation process, and autotuning
from overlapping; a conflicting invocation fails immediately and reports the
recorded lock owner. There are exactly two exceptions: RL-only `--survival-only`
runs (their config disables the LogServer) and Kim-only sweeps with
`--wbic-workers > 1`. Everything else, including runs that mix kim with RL,
takes the lock. `plot` and `analyse` never take it.

For a **Kim/WBIC-only** sweep, `--wbic-workers N` is the explicit exception:
each native process receives a distinct LogServer port (starting at
`--wbic-port-base`, default 5600) and a distinct local CSV path through its
`sim.sh -c` override. It cannot be combined with RL controllers. Start with a
small matched-seed serial/parallel validation before using a new host or a
larger worker count for archival data.

`--skip-existing` is accepted only when the force specification, seed, and
controller/model artifact hashes match `cell_meta.json`. Every traced
(non-`--survival-only`) cell requires `--trace-runs >= 1`, no-force controls
included, so delivery can be audited.

## Layout

```
run.py                 single entrypoint (dispatches test types)
core/
  forces.py            ForceSpec + impulse math + WBIC/-c & RL/%include builders
  controllers.py       kim/rudin/ours registry (kind, tag, model path)
  metrics.py           survival scoring (currently awaiting height-rule alignment)
  pubstyle.py          shared publication style: palette, rcParams, savefig()
  trace.py             downsampled per-episode trace_run*.csv archive + force audit
  runner.py            run_wbic (host), run_rl (docker exec), run_cell (+retry)
  _rl_eval.py          in-container RL evaluator (invoked by runner.run_rl)
  results.py           the only definition of RESULTS_DIR / ANALYSIS_DIR
                       (<test>/<tag>/<cell>/summary.csv layout) and the
                       host->container path map
  initstate.py         per-run mirror-symmetric initial-state / speed jitter
  configscan.py        reads %include-flavoured TOML and the MJCF (tests/tooling)
  paper_stats.py       paper estimands: survival AUC, multiplicity-aware inference
  _obs_adapter.py      pads/slices a checkpoint's observation width to the env's
tests/
  sweep.py             direction × impulse grid (also backs `probe`)
  ablation.py          toggle a force feature on/off
  inspect.py           scan one force parameter
  random_disturbance.py  RPY under the continuous random-push process of training
  robustness.py        held-out friction / sensor-noise / impulse-duration matrix
checkpoint_screen.py   `run.py select`: screen saved checkpoints on six directions
final_eval.py          test a checkpoint against the baseline J50 per direction
plot.py                survival figures -> $ULA_EVAL_ANALYSIS/<run>/
j50.py                 dose-response (J50) figures + tables -> $ULA_EVAL_ANALYSIS/
journal_metrics.py     episode + aggregate journal CSV tables (no plots)
journal_plots.py       tracking/CoT, torque/power, recovery-trace figures
archive/               pass-1 campaign launchers and the old workstation runbook
```

Outputs are never tracked: they default to the gitignored
`data/evaluation/{results,analysis}/` (see "Where evaluation data lives" above).

## Output

`$ULA_EVAL_RESULTS/<test>/<tag>/<cell>/summary.csv`, e.g.
`data/evaluation/results/sweep/rl_ours/fwd_2p5mps/summary.csv`. Current cells are
`<dir>_<v>mps` or `noforce`; legacy force-pulse cells use `<dir>_<J>Ns`.
Survival column is `survived`; index col is `run` (WBIC) or `episode` (RL).
Figures land in
`$ULA_EVAL_ANALYSIS/<run>/fig3_survival_{curves,heatmap,overall}.pdf`.
