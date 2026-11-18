> **Superseded (CMake-era plan).** Kept as a record; the build and workflow are now Bazel-based, see the root `README.md`.

> **PARTIALLY SUPERSEDED — 2026-08-25.** Tasks 1-8 are complete and stand.
> Task 9 is superseded: its B-vs-RL sweep is blocked because the WBIC baseline
> survives only 10% of undisturbed runs. See `docs/archive/gamma-line-record.md` — the baseline
> is now the critical path, ahead of further RL work.

# Controller Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the WBIC+MPC baseline and the RL-over-WBIC controller run under
identical robot, plant, and lower-level-controller parameters, so the
comparison isolates the RL layer.

**Architecture:** All shared parameters move into `config/default/control_params.toml`,
which both pipelines load; the RL pipeline gains that file through one
`%include` in `envpool.toml`. Hardcoded C++ constants (friction cone, body
height, floating-base weight, control period) become reads of that config. Two
test layers guard the result: a static test that parses the config files and
the MJCF, and a runtime check that diffs what the two live runtimes actually
resolved.

**Tech Stack:** C++17 / CMake / CTest (quadcontrol), MuJoCo MJCF, Python 3.12 +
pytest (evaluation harness), Bazel + Docker (EnvPool).

**Spec:** `docs/superpowers/specs/2026-08-18-controller-parity-design.md`

## Global Constraints

- Unitree Go2 joint torque limits, in this codebase's `[abad, hip, knee]`
  order: **`[23.7, 23.7, 45.43]`** N.m.
- Simulator friction coefficient: **0.6**. Controller friction cone:
  **0.45** (75 % margin).
- Commanded body height, both controllers: **0.32** m.
- Control / integration period, both pipelines: **0.002 s (500 Hz)**.
- `floating_base_weight`: **50** for both, this round. It stays a *separable*
  parameter — see the spec's classification section.
- Joint index layout in every log and torque vector is `[abad, hip, knee]`
  repeated per leg, stride 3: `range(offset, 12, 3)`.
- **Build and run: follow "Build and run workflow" below exactly.** Both
  pipelines have an established sequence; improvising one wastes time on
  problems that are already solved. C++ tests:
  `ctest --test-dir build --output-on-failure`. Python tests, from
  `quadcontrol/`:

  ```bash
  python3 -m pytest evaluations/tests/ -q --ignore=evaluations/tests/test_run_lock.py
  ```

- **Known-failing baseline, captured 2026-08-18 before any change in this
  plan.** These are pre-existing and unrelated; do not fix them here, and do
  not treat them as regressions. Anything *else* failing is yours:

  ```
  ERROR  evaluations/tests/test_run_lock.py            (ModuleNotFoundError: autotune)
  FAILED test_journal_plots.py::test_fig_tracking_cot_skips_and_writes_nothing_when_all_nan
  FAILED test_journal_plots.py::test_fig_tracking_cot_writes_real_files_with_usable_data
  FAILED test_journal_plots.py::test_fig_torque_power_skips_when_no_torque_or_power_data
  FAILED test_plot.py::test_main_auto_detects_present_controllers_and_uses_run_directory
  ```

  Baseline totals with `test_run_lock.py` ignored: **4 failed, 21 passed**.
  Each task below says "all pytest tests pass", which means *the tests that
  task touches* pass and this baseline is unchanged.
- Do **not** add `Co-Authored-By` or `Claude-Session` trailers to commits.
- **Stay in scope.** No refactors beyond what a task specifies, no OS-level
  changes, no package installs, no new dependencies without asking first.
- **Write smart code**: readable, and no longer or more complex than the
  problem needs. Match the surrounding style.

## Build and run workflow

Use these exact sequences. They are the project's established pipelines; do not
substitute hand-rolled bazel, pip, or `.so`-copy commands.

### quadcontrol (the MBC / baseline path)

```bash
cd /home/tarik/quadruped_ws/quadcontrol/build
cmake ..
cmake --build .
cmake --install .
cd ../bin && ./sim.sh
```

**`cmake --install .` is not optional.** `CMAKE_INSTALL_PREFIX` defaults to the
quadcontrol source directory (`CMakeLists.txt:12-13`), so the install step is
what places the binary at `quadcontrol/bin/simulation` — and that is the binary
`bin/sim.sh` and the whole evaluation harness (`evaluations/core/runner.py`)
actually execute. Building without installing leaves a stale `bin/simulation`,
so every test would silently score the *old* controller. Any task in this plan
that rebuilds C++ must run all three cmake steps before running the harness.

### EnvPool (the RL / proposed path)

The container is `envpool-dev` (image `envpool:$(DOCKER_TAG)`, currently `may`).

**The user starts it, not you.** `make docker-run` is interactive (`-it --rm`),
so it must be launched from the user's own terminal and it disappears when they
exit:

```bash
cd /home/tarik/quadruped_ws/envpool && make docker-run
```

If `docker ps --filter name=envpool-dev --format '{{.Names}}'` prints nothing,
**stop and ask the user to start the container.** Do not try to start it
yourself and do not invent a detached equivalent.

Inside the container, from the EnvPool source root — `make docker-run` mounts
the workspace at `/app`, so the source is at `/app/envpool`:

```bash
cd /app/envpool && make run
```

That one target is the whole build-and-test cycle: it bazel-builds the release
wheel, uninstalls and reinstalls the `envpool` pip package, and then runs
`examples/env_step.py` as a smoke test. Its build log goes to
`data/current/log.txt`. Always use it — never assemble the bazel/pip steps by
hand.

Two known build failures:

1. **No internet connection.** Bazel cannot fetch dependencies. Nothing to fix
   in the tree; restore connectivity and re-run.
2. **Rebuilding after the build folder was deleted.** The build fails on one
   specific line of a generated file, which must be deleted before `make run`
   will succeed. **The exact file and line are not recorded here yet — ask the
   user the first time you hit this, then add the answer to this section** so
   the next executor does not have to.

Both failures are environmental. Neither is a reason to modify the tree or to
work around `make run`.

## File Structure

| File | Responsibility |
|---|---|
| `evaluations/core/configscan.py` (new) | Parse `%include`-flavoured TOML and MJCF into plain dicts. Pure reader, no assertions. |
| `evaluations/tests/test_parameter_parity.py` (new) | Static assertions over those dicts: the declared shared parameters agree across files and match the Global Constraints. |
| `evaluations/parity_check.py` (new) | Runtime check: run one no-force episode per controller, diff the shared parameters each runtime actually resolved. |
| `config/default/control_params.toml` | Single source of truth for every shared parameter. |
| `config/robots/sim/envpool.toml` | RL overlay. Includes `control_params.toml`; keeps only RL-specific keys. |
| `config/robots/sim/envpool_train_*.toml` | Training overlays. Include `envpool.toml`; keep only training deltas. |
| `include/control/ControlParams.hh` | `MIT_UserParameters` gains `contact_mu`, `body_height`, `floating_base_weight`. |
| `src/modules/MdlControlParams.cc` | Reads the three new keys. |
| `include/controllers/wbc/WBC_Ctrl/ContactSet/SingleContact.hpp` + `.cpp` | `setMu()` rebuilds the friction-cone matrix. |
| `src/controllers/wbc/LocomotionCtrl/LocomotionCtrl.cpp` | Pushes `contact_mu` into the four contacts each update. |
| `src/controllers/mpc/convex/ConvexMPCLocomotion.{h,cpp}` | Reads `contact_mu` and `body_height` instead of hardcoding. |
| `src/modules/MdlRLLocomotionState.cc` | Uses the configured body height; drops the spawn-derived estimate. |
| `src/supervisor/SupervisorStates.cc` | Reads `floating_base_weight` instead of hardcoding 50 / 1000. |
| `src/supervisor/main.cc` | Derives the module step period from the MuJoCo model. |
| `models/go2/scene.xml` | Explicit `<option timestep>`, per-joint `forcerange`, floor friction. |
| `models/go2/robot.xml` | Foot-geom friction. |
| `src/tests/test_contact_friction.cc` (new) | C++ unit test for `SingleContact::setMu`. |

---

### Task 1: Static parity harness and per-joint torque limits

Builds the config reader every later task tests against, and lands the first
fix on top of it.

**Files:**
- Create: `evaluations/core/configscan.py`
- Create: `evaluations/tests/test_parameter_parity.py`
- Modify: `config/default/control_params.toml:31`
- Modify: `config/robots/sim/envpool.toml:60`
- Modify: `include/modules/MdlLegController.hh:58`
- Modify: `include/estimators/StateEstimatorTypes.hh:125`
- Modify: `models/go2/scene.xml` (12 `<motor>` elements)

**Interfaces:**
- Produces: `configscan.read_config(path, search_dirs=None) -> dict[str, dict[str, object]]`,
  `configscan.mjcf_actuator_forceranges(path) -> dict[str, list[float]]`,
  `configscan.mjcf_geom_frictions(path) -> dict[str, list[float]]`.
  Tasks 3-7 all consume `read_config`.
- Produces: `test_parameter_parity.py` module constants `SIM_DIR`, `DEFAULT_DIR`,
  `MODEL_DIR`, `GO2_TORQUE_NM`, consumed by later tasks that extend the file.

- [ ] **Step 1: Write the config reader**

Create `evaluations/core/configscan.py`:

```python
#!/usr/bin/env python3
"""configscan.py — read quadcontrol's %include-flavoured TOML and the MJCF.

quadcontrol's config files are TOML except for `%include <file>` lines, which
the C++ loader (rtcore ConfigInput) splices in at that point. Later keys win
over earlier ones, so an include at the top acts as a base layer. This module
reproduces that resolution for tests and tooling; it asserts nothing.
"""

from __future__ import annotations

import ast
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

Config = Dict[str, Dict[str, object]]


def _parse_value(text: str):
    text = text.strip()
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _strip_comment(line: str) -> str:
    out, in_string = [], False
    for ch in line:
        if ch == '"':
            in_string = not in_string
        if ch == "#" and not in_string:
            break
        out.append(ch)
    return "".join(out)


def read_config(path: Path, search_dirs: Optional[List[Path]] = None) -> Config:
    """Flatten one config file (following %include) into {section: {key: value}}."""
    path = Path(path)
    dirs = [path.parent] + [Path(d) for d in (search_dirs or [])]
    config: Config = {}
    section = ""
    pending: List[str] = []

    for raw in path.read_text().splitlines():
        line = _strip_comment(raw).strip()
        if not line and not pending:
            continue

        if not pending and line.startswith("%include"):
            name = line.split(None, 1)[1].strip()
            for base in dirs:
                candidate = (base / name).resolve()
                if candidate.is_file():
                    for sec, keys in read_config(candidate, search_dirs).items():
                        config.setdefault(sec, {}).update(keys)
                    break
            else:
                raise FileNotFoundError(f"{path}: cannot resolve %include {name}")
            continue

        if not pending and line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            config.setdefault(section, {})
            continue

        pending.append(line)
        joined = " ".join(pending)
        if joined.count("[") != joined.count("]"):
            continue          # multi-line list still open
        pending = []
        if "=" not in joined:
            continue
        key, _, value = joined.partition("=")
        config.setdefault(section, {})[key.strip()] = _parse_value(value)

    return config


def mjcf_actuator_forceranges(path: Path) -> Dict[str, List[float]]:
    """{actuator joint name: [lo, hi]} for every motor that sets forcerange."""
    root = ET.parse(Path(path)).getroot()
    out: Dict[str, List[float]] = {}
    for motor in root.iter("motor"):
        joint = motor.get("joint")
        span = motor.get("forcerange")
        if joint and span:
            out[joint] = [float(v) for v in span.split()]
    return out


def mjcf_geom_frictions(path: Path) -> Dict[str, List[float]]:
    """{geom name: friction triplet} for every *named* geom that sets friction."""
    root = ET.parse(Path(path)).getroot()
    out: Dict[str, List[float]] = {}
    for geom in root.iter("geom"):
        name = geom.get("name")
        friction = geom.get("friction")
        if name and friction:
            out[name] = [float(v) for v in friction.split()]
    return out
```

- [ ] **Step 2: Write the failing torque test**

Create `evaluations/tests/test_parameter_parity.py`:

```python
"""Static parity: the shared parameters agree across every config file.

These read the files rather than the running system, so they are fast and
catch drift at commit time. The runtime counterpart is evaluations/parity_check.py.
"""

from pathlib import Path

import pytest

from evaluations.core import configscan

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO / "config" / "default"
SIM_DIR = REPO / "config" / "robots" / "sim"
MODEL_DIR = REPO / "models" / "go2"

# Unitree Go2, in this codebase's [abad, hip, knee] joint order.
GO2_TORQUE_NM = [23.7, 23.7, 45.43]

RL_CONFIGS = ["envpool.toml"]


def _shared(name):
    return configscan.read_config(SIM_DIR / name, search_dirs=[DEFAULT_DIR])


def test_default_torque_limit_is_go2():
    config = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert config["control_parameters"]["max_torque"] == GO2_TORQUE_NM


@pytest.mark.parametrize("name", RL_CONFIGS)
def test_rl_configs_do_not_override_torque(name):
    text = (SIM_DIR / name).read_text()
    assert "max_torque" not in text, (
        f"{name} overrides max_torque; it is a shared parameter and belongs "
        f"only in config/default/control_params.toml"
    )


def test_mjcf_forcerange_matches_go2():
    ranges = configscan.mjcf_actuator_forceranges(MODEL_DIR / "scene.xml")
    assert len(ranges) == 12, f"expected 12 actuators, found {len(ranges)}"
    for joint, span in ranges.items():
        if "abad" in joint:
            expected = GO2_TORQUE_NM[0]
        elif "hip" in joint:
            expected = GO2_TORQUE_NM[1]
        elif "knee" in joint:
            expected = GO2_TORQUE_NM[2]
        else:
            pytest.fail(f"unrecognised actuator joint {joint}")
        assert span == [-expected, expected], f"{joint}: {span}"
```

- [ ] **Step 3: Run the tests to verify they fail**

```bash
cd /home/tarik/quadruped_ws/quadcontrol
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: 3 failures.
`test_default_torque_limit_is_go2` — `[23.7, 45.43, 45.43] != [23.7, 23.7, 45.43]`.
`test_rl_configs_do_not_override_torque` — `envpool.toml` contains `max_torque`.
`test_mjcf_forcerange_matches_go2` — `[-125.0, 125.0] != [-23.7, 23.7]`.

- [ ] **Step 4: Fix the TOML**

In `config/default/control_params.toml:31`:

```toml
# [active] Used in src/modules/MdlLegController.cc to bound commanded joint torque.
# Unitree Go2 datasheet limits, [abad, hip, knee]. SHARED — both pipelines.
max_torque = [23.7, 23.7, 45.43]
```

In `config/robots/sim/envpool.toml`, delete the `max_torque` line (line 60)
from the `[control_parameters]` block entirely. Do not replace it — the value
now arrives via the include added in Task 2.

- [ ] **Step 5: Fix the compiled defaults**

`include/modules/MdlLegController.hh:58`:

```cpp
  Vec3<float> _max_torque = Vec3<float>(23.7f, 23.7f, 45.43f);
```

`include/estimators/StateEstimatorTypes.hh:125`:

```cpp
  Vec3<double> max_torque = Vec3<double>(23.7, 23.7, 45.43);
```

- [ ] **Step 6: Fix the MJCF actuators**

In `models/go2/scene.xml`, replace all 12 `forcerange="-125 125"` attributes
with the per-joint limit. Every `abad_N_torque` and `hip_N_joint` motor becomes
`forcerange="-23.7 23.7"`; every `knee_N_joint` motor becomes
`forcerange="-45.43 45.43"`. For example:

```xml
    <motor name="go2/abad_1_torque" joint="go2/abad_1_joint" forcelimited="true"
      forcerange="-23.7 23.7" />
    <motor name="go2/hip_1_joint" joint="go2/hip_1_joint" forcelimited="true"
      forcerange="-23.7 23.7" />
    <motor name="go2/knee_1_joint" joint="go2/knee_1_joint" forcelimited="true"
      forcerange="-45.43 45.43" />
```

- [ ] **Step 7: Run the tests to verify they pass**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: 3 passed.

- [ ] **Step 8: Rebuild and run the C++ tests**

```bash
(cd build && cmake .. && cmake --build . && cmake --install .) \
  && ctest --test-dir build --output-on-failure
```

Expected: build succeeds, 1/1 test passes.

- [ ] **Step 9: Commit**

```bash
git add evaluations/core/configscan.py evaluations/tests/test_parameter_parity.py \
        config/default/control_params.toml config/robots/sim/envpool.toml \
        include/modules/MdlLegController.hh include/estimators/StateEstimatorTypes.hh \
        models/go2/scene.xml
git commit -m "fix: use Go2's actual per-joint torque limits everywhere"
```

---

### Task 1b: Per-joint torque saturation metric

`metrics.py` scores saturation against one scalar 65.0 N.m for both
controllers. With the real limits the baseline can never reach 0.99 x 65, so
its saturation is reported as 0 by construction. Do this immediately after
Task 1 — the two changes describe the same limit.

**Files:**
- Modify: `evaluations/core/metrics.py:34,396-398`
- Modify: `evaluations/journal_metrics.py:314`
- Modify: `evaluations/tests/test_journal_metrics.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `metrics.TORQUE_LIMIT_NM: list[float]` — a 3-element
  `[abad, hip, knee]` vector replacing the former scalar. Anything importing
  the old scalar must be updated; `journal_metrics.py:314` is the only
  in-tree consumer.

- [ ] **Step 1: Confirm the only consumers**

```bash
grep -rn "TORQUE_LIMIT_NM" evaluations/
```

Expected: exactly three hits — the definition in `core/metrics.py:34`, its use
in `_effort` around line 397, and the export in `journal_metrics.py:314`. If
there are more, every one must be updated in this task.

- [ ] **Step 2: Write the failing test**

Append to `evaluations/tests/test_journal_metrics.py`:

```python
def test_torque_saturation_is_scored_per_joint():
    """A knee at 45.43 N.m is saturated; an abad at 45.43 is impossible.

    The former scalar 65.0 limit reported zero saturation for every joint,
    because no joint's real limit reaches 0.99 * 65.
    """
    assert list(M.TORQUE_LIMIT_NM) == [23.7, 23.7, 45.43]

    # 12 joints, [abad, hip, knee] x 4. Saturate only the knees.
    saturated = []
    for leg in range(4):
        saturated.extend([0.0, 0.0, 45.43])

    rows = []
    for step in range(3):
        row = _row(step * 0.5)
        for joint in range(12):
            row[M.COL_JOINT_TAU.format(joint)] = str(saturated[joint])
            row[M.COL_JOINT_VEL.format(joint)] = "0.0"
        rows.append(row)

    out = M.compute_metrics(rows)
    assert out["torque_saturation_fraction"] == pytest.approx(4 / 12)
```

- [ ] **Step 3: Run it to verify it fails**

```bash
python3 -m pytest evaluations/tests/test_journal_metrics.py::test_torque_saturation_is_scored_per_joint -q
```

Expected: FAIL — `TORQUE_LIMIT_NM` is the float `65.0`, so `list()` raises
`TypeError`.

- [ ] **Step 4: Make the limit per-joint**

In `evaluations/core/metrics.py`, replace line 34:

```python
# Unitree Go2 per-joint limits, [abad, hip, knee], matching
# config/default/control_params.toml. The log lays joints out as
# [abad, hip, knee] x 4 legs, stride 3.
TORQUE_LIMIT_NM = [23.7, 23.7, 45.43]
```

and replace the saturation computation in `_effort`:

```python
    saturated_samples = 0
    for sample in samples:
        for joint, torque in enumerate(sample[1]):
            if abs(torque) >= 0.99 * TORQUE_LIMIT_NM[joint % 3]:
                saturated_samples += 1
    out["torque_saturation_fraction"] = saturated_samples / len(all_tau)
```

- [ ] **Step 5: Update the export**

In `evaluations/journal_metrics.py:314`, the value is now a list, so record it
per joint:

```python
        "torque_limit_abad_Nm": M.TORQUE_LIMIT_NM[0],
        "torque_limit_hip_Nm": M.TORQUE_LIMIT_NM[1],
        "torque_limit_knee_Nm": M.TORQUE_LIMIT_NM[2],
```

- [ ] **Step 6: Run the tests**

```bash
python3 -m pytest evaluations/tests/test_journal_metrics.py -q
```

Expected: all pass, including the new test. If an existing test asserted the
old `torque_limit_Nm` key, update it to the three new keys — that is a real
consequence of the change, not a test to work around.

- [ ] **Step 7: Commit**

```bash
git add evaluations/core/metrics.py evaluations/journal_metrics.py \
        evaluations/tests/test_journal_metrics.py
git commit -m "fix: score torque saturation against each joint's real limit"
```

---

### Task 2: RL pipeline loads the shared control parameters

The RL runtime loads only `envpool.toml`, so every WBIC gain silently falls
back to a compiled default. One `%include` fixes it — `rtcore`'s `findFile`
concatenates search dir and name and calls `fopen`, so a `../` path resolves.

**Files:**
- Modify: `config/robots/sim/envpool.toml:1-3`
- Modify: `evaluations/tests/test_parameter_parity.py`

**Interfaces:**
- Consumes: `configscan.read_config`, `SIM_DIR`, `DEFAULT_DIR` from Task 1.
- Produces: `test_parameter_parity.SHARED_USER_KEYS` — the list of
  `[user_parameters]` keys that must be identical across pipelines. Tasks 4-6
  append to it.

- [ ] **Step 1: Write the failing test**

Append to `evaluations/tests/test_parameter_parity.py`:

```python
# [user_parameters] keys that describe the shared lower-level controller.
SHARED_USER_KEYS = [
    "Kp_body", "Kd_body",
    "Kp_ori", "Kd_ori",
    "Kp_foot", "Kd_foot",
    "Kp_joint", "Kd_joint",
]


@pytest.mark.parametrize("name", RL_CONFIGS)
def test_rl_config_inherits_shared_control_params(name):
    """The RL overlay must resolve the same shared values as the MBC path."""
    baseline = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    rl = _shared(name)
    for key in SHARED_USER_KEYS:
        assert key in rl.get("user_parameters", {}), (
            f"{name} does not resolve user_parameters.{key}; it is missing the "
            f"%include of ../default/control_params.toml"
        )
        assert rl["user_parameters"][key] == baseline["user_parameters"][key], (
            f"{name} disagrees with control_params.toml on {key}"
        )
    assert rl["control_parameters"]["max_torque"] == GO2_TORQUE_NM
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py::test_rl_config_inherits_shared_control_params -q
```

Expected: FAIL — `envpool.toml does not resolve user_parameters.Kp_body`.

- [ ] **Step 3: Add the include**

At the top of `config/robots/sim/envpool.toml`, make the first three lines:

```toml
# envpool.toml - MuJoCo simulation configuration entrypoint for EnvPool RL.
#
# The shared robot / plant / lower-level-controller parameters live in
# control_params.toml, which the native MBC pipeline loads via list.toml. The
# RL runtime loads only this file, so it includes them here. Keep this include
# FIRST: later keys win, so everything below is an intentional RL override.
%include ../default/control_params.toml
%include simulation.toml
```

- [ ] **Step 4: Run the test to verify it passes**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: all passed.

- [ ] **Step 5: Verify the runtime resolves it too**

The Python reader and the C++ loader must agree. Start the container and load
the config through the real runtime:

First confirm the container is up — if this prints nothing, stop and ask the
user to run `make docker-run` (see "Build and run workflow"):

```bash
docker ps --filter name=envpool-dev --format '{{.Names}}'
```

Rebuild EnvPool against the changed config, then load it:

```bash
docker exec envpool-dev bash -lc 'cd /app/envpool && make run'
docker exec envpool-dev bash -lc 'cd /app/envpool && python3 -c "
import envpool
env = envpool.make_gym(\"Humanoid-v4\", num_envs=1)
env.reset()
print(\"config loaded OK\")
"'
```

Expected: `make run` ends with `examples/env_step.py` output and a total build
time, then `config loaded OK` with no `Failed to load sim config` on stderr.

- [ ] **Step 6: Commit**

```bash
git add config/robots/sim/envpool.toml evaluations/tests/test_parameter_parity.py
git commit -m "fix: load the shared control parameters in the RL pipeline"
```

---

### Task 3: Collapse the training configs onto envpool.toml

`envpool_train_{X,Y,Z,Z2}.toml` are full parallel copies. That duplication is
how the 65 vs 23.7 train/eval torque drift happened.

**Files:**
- Modify: `config/robots/sim/envpool_train_X.toml`
- Modify: `config/robots/sim/envpool_train_Y.toml`
- Modify: `config/robots/sim/envpool_train_Z.toml`
- Modify: `config/robots/sim/envpool_train_Beta1.toml`
- Modify: `config/robots/sim/envpool_train_Z_verify.toml`
- Modify: `evaluations/tests/test_parameter_parity.py`

**Interfaces:**
- Consumes: `RL_CONFIGS`, `SHARED_USER_KEYS`, `_shared` from Tasks 1-2.
- Produces: `RL_CONFIGS` extended to every `envpool*.toml`, so all existing
  parametrized tests automatically cover the training overlays.

- [ ] **Step 1: Extend the test to cover every RL config**

In `evaluations/tests/test_parameter_parity.py`, replace the `RL_CONFIGS`
definition from Task 1 with:

```python
RL_CONFIGS = sorted(p.name for p in SIM_DIR.glob("envpool*.toml"))
```

- [ ] **Step 2: Run to verify it fails**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: failures for each `envpool_train_*.toml` — they override
`max_torque` and do not resolve the shared user parameters.

- [ ] **Step 3: Rewrite each training config as an overlay**

For each of the five files, delete every section that merely restates
`envpool.toml`, and replace the header. `envpool_train_X.toml` becomes:

```toml
# Training overlay for the X policy. Inherits the shared robot/plant/controller
# parameters and every RL default from envpool.toml; only training-specific
# deltas belong below.
%include envpool.toml

[simulation]
external_force_mode = "random"
external_force_max = [40.0, 40.0, 20.0]
```

Keep exactly the keys that differ from `envpool.toml` for that run. Delete
`max_torque`, `model_path`, `urdf_path`, `initial_position`,
`initial_leg_joint_deg`, `controller_dt` and every unchanged
`[rl_command_source]` key. Preserve each file's existing explanatory comments
about *why* its deltas were chosen — those are experiment provenance.

Check what actually differs before deleting:

```bash
for f in envpool_train_X envpool_train_Y envpool_train_Z envpool_train_Beta1 envpool_train_Z_verify; do
  echo "=== $f"
  python3 -c "
from pathlib import Path
import sys; sys.path.insert(0, 'evaluations')
from core import configscan
d = Path('config/default'); s = Path('config/robots/sim')
base = configscan.read_config(s/'envpool.toml', search_dirs=[d])
cur  = configscan.read_config(s/'$f.toml',      search_dirs=[d])
for sec in sorted(cur):
    for k, v in sorted(cur[sec].items()):
        if base.get(sec, {}).get(k) != v:
            print(f'  [{sec}] {k} = {v}')
"
done
```

Every line this prints must survive in the rewritten overlay. Everything else
goes.

- [ ] **Step 4: Verify each overlay resolves identically to before**

Re-run the diff command from Step 3. The output must be unchanged from the
run you captured before editing.

- [ ] **Step 5: Run the tests**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: all passed.

- [ ] **Step 6: Commit**

```bash
git add config/robots/sim/envpool_train_*.toml evaluations/tests/test_parameter_parity.py
git commit -m "refactor: make the training configs overlays on envpool.toml"
```

---

### Task 4: Shared friction coefficient

Both controllers hardcode mu = 0.12 while the simulator runs MuJoCo's default
1.0. Set the plant to 0.6 and both cones to 0.45 through one config knob.

**Files:**
- Modify: `include/control/ControlParams.hh:25` (after `cmpc_bonus_swing`)
- Modify: `src/modules/MdlControlParams.cc:90` (in the `[user_parameters]` block)
- Modify: `include/controllers/wbc/WBC_Ctrl/ContactSet/SingleContact.hpp`
- Modify: `src/controllers/wbc/ContactSet/SingleContact.cpp:6-30`
- Modify: `src/controllers/wbc/LocomotionCtrl/LocomotionCtrl.cpp` (`_ParameterSetup`)
- Modify: `src/controllers/mpc/convex/ConvexMPCLocomotion.cpp:43,630`
- Modify: `config/default/control_params.toml` (`[user_parameters]`)
- Modify: `models/go2/robot.xml` (4 foot geoms)
- Modify: `models/go2/scene.xml` (floor geom)
- Create: `src/tests/test_contact_friction.cc`
- Modify: `src/tests/CMakeLists.txt`
- Modify: `evaluations/tests/test_parameter_parity.py`

**Interfaces:**
- Consumes: `MIT_UserParameters` from `include/control/ControlParams.hh`.
- Produces: `MIT_UserParameters::contact_mu` (double, default 0.45);
  `SingleContact<T>::setMu(T mu)` which rebuilds `Contact::Uf_` in place.
  Task 8 logs `contact_mu`.

- [ ] **Step 1: Write the failing C++ test**

Create `src/tests/test_contact_friction.cc`:

```cpp
/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include <cassert>
#include <cmath>
#include <iostream>

#include "control/ControlParams.hh"
#include "controllers/wbc/WBC_Ctrl/ContactSet/SingleContact.hpp"
#include "dynamics/FloatingBaseModel.h"

// Exposes the protected friction-cone matrix for assertion.
template <typename T>
class TestableContact : public SingleContact<T> {
 public:
  TestableContact(const FloatingBaseModel<T>* robot, int pt)
      : SingleContact<T>(robot, pt) {}
  const DMat<T>& coneMatrix() const { return this->Uf_; }
};

int main() {
  const double kTol = 1e-9;

  // The default must be the shared value, not the legacy 0.12.
  quadruped::MIT_UserParameters params;
  assert(std::fabs(params.contact_mu - 0.45) < kTol);

  FloatingBaseModel<double> model;
  TestableContact<double> contact(&model, 0);

  // Rows 1..4 encode |Fx| <= mu*Fz and |Fy| <= mu*Fz; column 2 holds mu.
  contact.setMu(0.45);
  for (int row = 1; row <= 4; ++row) {
    assert(std::fabs(contact.coneMatrix()(row, 2) - 0.45) < kTol);
  }

  // setMu must overwrite, not accumulate.
  contact.setMu(0.6);
  for (int row = 1; row <= 4; ++row) {
    assert(std::fabs(contact.coneMatrix()(row, 2) - 0.6) < kTol);
  }

  // The normal-force rows are untouched by mu.
  assert(std::fabs(contact.coneMatrix()(0, 2) - 1.0) < kTol);
  assert(std::fabs(contact.coneMatrix()(5, 2) + 1.0) < kTol);

  std::cout << "test_contact_friction: PASS" << std::endl;
  return 0;
}
```

Register it in `src/tests/CMakeLists.txt`:

```cmake
add_executable(test_contact_friction test_contact_friction.cc)
target_link_libraries(test_contact_friction quadruped)
add_test(NAME test_contact_friction COMMAND test_contact_friction)
```

- [ ] **Step 2: Run it to verify it fails**

```bash
(cd build && cmake .. && cmake --build .) 2>&1 | tail -20
```

Expected: compile error — `'contact_mu' is not a member of 'quadruped::MIT_UserParameters'`
and `'class SingleContact<double>' has no member named 'setMu'`.

- [ ] **Step 3: Add the parameter**

In `include/control/ControlParams.hh`, immediately after `cmpc_bonus_swing`:

```cpp
  // SHARED. Coulomb friction coefficient assumed by the WBIC contact cone and
  // the convex-MPC force constraints. Held at 75% of the simulator's 0.6 so
  // the controllers keep a margin against an uncertain surface.
  double contact_mu = 0.45;
```

In `src/modules/MdlControlParams.cc`, in the `[user_parameters]` block right
after the `cmpc_bonus_swing` read:

```cpp
    _userParams.contact_mu =
        user.getDouble("contact_mu", _userParams.contact_mu);
```

In `config/default/control_params.toml`, in `[user_parameters]` after
`cmpc_bonus_swing`:

```toml
# [active] SHARED. Friction coefficient used by the WBIC contact cone
# (SingleContact) and the convex-MPC force constraints. 75% of the simulator's
# 0.6 (models/go2: foot and floor geoms), leaving a margin for surface
# uncertainty.
contact_mu = 0.45
```

- [ ] **Step 4: Add `setMu` to SingleContact**

In `include/controllers/wbc/WBC_Ctrl/ContactSet/SingleContact.hpp`, add to the
public section:

```cpp
  void setMu(T mu);
```

In `src/controllers/wbc/ContactSet/SingleContact.cpp`, replace the hardcoded
`T mu(0.12);` block in the constructor with a call, and add the method. The
constructor becomes:

```cpp
template <typename T>
SingleContact<T>::SingleContact(const FloatingBaseModel<T>* robot, int pt)
    : ContactSpec<T>(3), _max_Fz(650.), _contact_pt(pt), _dim_U(6) {
  Contact::idx_Fz_ = 2;
  robot_sys_ = robot;
  Contact::Jc_ = DMat<T>(Contact::dim_contact_, cheetah::dim_config);
  Contact::JcDotQdot_ = DVec<T>::Zero(Contact::dim_contact_);
  Contact::Uf_ = DMat<T>::Zero(_dim_U, Contact::dim_contact_);

  // Seeded with the shared default; LocomotionCtrl::_ParameterSetup pushes the
  // configured value on every update.
  setMu(static_cast<T>(quadruped::MIT_UserParameters().contact_mu));
}

template <typename T>
void SingleContact<T>::setMu(T mu) {
  Contact::Uf_.setZero();

  Contact::Uf_(0, 2) = 1.;

  Contact::Uf_(1, 0) = 1.;
  Contact::Uf_(1, 2) = mu;
  Contact::Uf_(2, 0) = -1.;
  Contact::Uf_(2, 2) = mu;

  Contact::Uf_(3, 1) = 1.;
  Contact::Uf_(3, 2) = mu;
  Contact::Uf_(4, 1) = -1.;
  Contact::Uf_(4, 2) = mu;

  // Upper bound of normal force
  Contact::Uf_(5, 2) = -1.;
}
```

Add `#include "control/ControlParams.hh"` to that file's includes.

- [ ] **Step 5: Push the configured value each update**

In `src/controllers/wbc/LocomotionCtrl/LocomotionCtrl.cpp`, inside
`_ParameterSetup`, after the existing `for` loop closes:

```cpp
  for (size_t leg(0); leg < 4; ++leg) {
    ((SingleContact<T>*)_foot_contact[leg])->setMu(
        static_cast<T>(param->contact_mu));
  }
```

- [ ] **Step 6: Use it in the convex MPC**

In `src/controllers/mpc/convex/ConvexMPCLocomotion.cpp`, the constructor call
at line 43 runs before `_parameters` is usable, so seed it with the struct
default:

```cpp
  setup_problem(dtMPC, horizonLength, quadruped::MIT_UserParameters().contact_mu, 650);
```

and the per-iteration call at line 630 reads the live value:

```cpp
  setup_problem(dtMPC, horizonLength, _parameters->contact_mu, 650);
```

- [ ] **Step 7: Set the simulator friction**

In `models/go2/robot.xml`, add `friction="0.6 0.005 0.0001"` to each of the
four foot geoms:

```xml
            <geom name="go2/foot_1" size="0.022" pos="0 0 -0.213" rgba="0 0 0 0.9" friction="0.6 0.005 0.0001"/>
```

Repeat for `go2/foot_2`, `go2/foot_3` and `go2/foot_4`, changing only the name.

In `models/go2/scene.xml`, the floor geom:

```xml
    <geom name="floor" size="0 0 1" type="plane" material="grid" friction="0.6 0.005 0.0001" />
```

- [ ] **Step 8: Add the static friction test**

Append to `evaluations/tests/test_parameter_parity.py`:

```python
SIM_MU = 0.6
CONTROLLER_MU = 0.45      # 75 % margin against SIM_MU


def test_controller_mu_is_configured_with_margin():
    config = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert config["user_parameters"]["contact_mu"] == CONTROLLER_MU
    assert CONTROLLER_MU == pytest.approx(0.75 * SIM_MU)


def test_sim_friction_is_explicit_on_both_contact_surfaces():
    """MuJoCo defaults to mu=1.0 when unset; both surfaces must state 0.6."""
    frictions = configscan.mjcf_geom_frictions(MODEL_DIR / "robot.xml")
    frictions.update(configscan.mjcf_geom_frictions(MODEL_DIR / "scene.xml"))
    for name in ["go2/foot_1", "go2/foot_2", "go2/foot_3", "go2/foot_4", "floor"]:
        assert name in frictions, f"{name} does not set friction explicitly"
        assert frictions[name][0] == SIM_MU, f"{name}: {frictions[name]}"
```

- [ ] **Step 9: Build and run every test**

```bash
(cd build && cmake .. && cmake --build . && cmake --install .) \
  && ctest --test-dir build --output-on-failure
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: 2/2 ctest tests pass (`test_contact_friction: PASS` in the output),
all pytest tests pass.

- [ ] **Step 10: Commit**

```bash
git add include/control/ControlParams.hh src/modules/MdlControlParams.cc \
        include/controllers/wbc/WBC_Ctrl/ContactSet/SingleContact.hpp \
        src/controllers/wbc/ContactSet/SingleContact.cpp \
        src/controllers/wbc/LocomotionCtrl/LocomotionCtrl.cpp \
        src/controllers/mpc/convex/ConvexMPCLocomotion.cpp \
        config/default/control_params.toml models/go2/robot.xml models/go2/scene.xml \
        src/tests/test_contact_friction.cc src/tests/CMakeLists.txt \
        evaluations/tests/test_parameter_parity.py
git commit -m "fix: share one friction coefficient between controllers and sim"
```

---

### Task 5: Shared body height

The baseline's effective height is 0.30, forced by a robot-type switch. The RL
path derives its own from the simulator spawn height. Both become 0.32 from
config.

**Files:**
- Modify: `include/control/ControlParams.hh` (after `contact_mu`)
- Modify: `src/modules/MdlControlParams.cc` (after the `contact_mu` read)
- Modify: `config/default/control_params.toml` (`[user_parameters]`)
- Modify: `include/controllers/mpc/convex/ConvexMPCLocomotion.h:139-141`
- Modify: `src/controllers/mpc/convex/ConvexMPCLocomotion.cpp:118-124,230-232`
- Modify: `src/modules/MdlRLLocomotionState.cc:126-201`
- Modify: `evaluations/tests/test_parameter_parity.py`

**Interfaces:**
- Produces: `MIT_UserParameters::body_height` (double, default 0.32).
  Task 8 logs `body_height`.

- [ ] **Step 1: Write the failing test**

Append to `evaluations/tests/test_parameter_parity.py`:

```python
BODY_HEIGHT_M = 0.32


def test_body_height_is_configured():
    config = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert config["user_parameters"]["body_height"] == BODY_HEIGHT_M


def test_body_height_is_not_hardcoded_in_either_controller():
    """Both pipelines must read the knob, not carry their own constant."""
    mpc = (REPO / "src/controllers/mpc/convex/ConvexMPCLocomotion.cpp").read_text()
    assert "_body_height = 0.3;" not in mpc, (
        "the MINI_CHEETAH robot-type switch still forces 0.3"
    )
    rl = (REPO / "src/modules/MdlRLLocomotionState.cc").read_text()
    assert "_reset_body_height = state.position[2]" not in rl, (
        "the RL path still derives its height from the spawn pose"
    )
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py -k body_height -q
```

Expected: 2 failures — `body_height` missing from the config, and both
hardcoded forms still present.

- [ ] **Step 3: Add the parameter**

In `include/control/ControlParams.hh`, after `contact_mu`:

```cpp
  // SHARED. Commanded trunk height in metres. Both the convex MPC and the RL
  // locomotion state issue this as pBody_des[2], so the two controllers hold
  // the same stance and the comparison is not confounded by posture.
  double body_height = 0.32;
```

In `src/modules/MdlControlParams.cc`, after the `contact_mu` read:

```cpp
    _userParams.body_height =
        user.getDouble("body_height", _userParams.body_height);
```

In `config/default/control_params.toml`, after `contact_mu`:

```toml
# [active] SHARED. Commanded trunk height (m), issued as pBody_des[2] by both
# ConvexMPCLocomotion and MdlRLLocomotionState.
body_height = 0.32
```

- [ ] **Step 4: Use it in the convex MPC**

In `include/controllers/mpc/convex/ConvexMPCLocomotion.h`, replace lines
138-142 with:

```cpp
  // Overwritten from _parameters->body_height on every run(); this default is
  // only used before the first update.
  float _body_height = 0.32;

  float _body_height_running = 0.32;
  float _body_height_jumping = 0.36;
```

In `src/controllers/mpc/convex/ConvexMPCLocomotion.cpp`, replace the robot-type
switch at lines 118-124 with a read of the shared knob:

```cpp
  // The height is a shared task parameter, not a robot-type property: the RL
  // pipeline commands the same value so both controllers hold one stance.
  _body_height = static_cast<float>(user_params->body_height);
```

and the fallback at lines 230-232:

```cpp
  if(_body_height < 0.02) {
    _body_height = static_cast<float>(user_params->body_height);
  }
```

If `user_params` is not in scope at line 230, use `_parameters->body_height` —
the member assigned in the constructor.

- [ ] **Step 5: Use it in the RL locomotion state**

In `src/modules/MdlRLLocomotionState.cc`, delete the spawn-capture block inside
`if (!_initialized)` that assigns `_reset_body_height` from
`state.position[2]`, keeping the rest of the initialisation:

```cpp
  if (!_initialized) {
    _v_body_des.setZero();
    _world_position_desired[0] = state.position[0];
    _world_position_desired[1] = state.position[1];
    _world_position_desired[2] = 0.0f;
    _initialized = true;
  }
```

Replace the height-filter block (the `accum_foot_des_z` / `target_height` /
`_filtered_body_height` computation) with the configured constant:

```cpp
  // Shared with the convex-MPC baseline: one commanded stance height, so the
  // controllers differ only in the RL layer. Replaces the former
  // spawn-derived, swing-foot-averaged estimate.
  const auto* user_params = _control_params->userParams();
  cmd.pBody_des[2] = user_params
                         ? static_cast<float>(user_params->body_height)
                         : 0.32f;
```

Leave the `accum_foot_des_z` accumulation in the leg loop only if something
else reads it; otherwise delete that line too. Then remove the now-unused
`_reset_body_height` and `_filtered_body_height` members from
`include/modules/MdlRLLocomotionState.hh` and their assignments in
`resetState()`.

- [ ] **Step 6: Build and run the tests**

```bash
(cd build && cmake .. && cmake --build . && cmake --install .) \
  && ctest --test-dir build --output-on-failure
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: build clean with no unused-variable warnings, 2/2 ctest pass, all
pytest pass.

- [ ] **Step 7: Commit**

```bash
git add include/control/ControlParams.hh src/modules/MdlControlParams.cc \
        config/default/control_params.toml \
        include/controllers/mpc/convex/ConvexMPCLocomotion.h \
        src/controllers/mpc/convex/ConvexMPCLocomotion.cpp \
        include/modules/MdlRLLocomotionState.hh src/modules/MdlRLLocomotionState.cc \
        evaluations/tests/test_parameter_parity.py
git commit -m "fix: command one shared body height in both controllers"
```

---

### Task 6: Configurable floating-base weight, 50 for both

Stays a *separable* parameter — it may differ between training and inference —
but the two hardcoded values (50 and 1000) become one readable knob.

**Files:**
- Modify: `include/control/ControlParams.hh` (after `body_height`)
- Modify: `src/modules/MdlControlParams.cc` (after the `body_height` read)
- Modify: `config/default/control_params.toml` (`[user_parameters]`)
- Modify: `src/supervisor/SupervisorStates.cc:264-270,376-384`
- Modify: `src/modules/MdlRLLocomotionState.cc:213-221`
- Modify: `config/robots/sim/envpool.toml` (`[rl_command_source]`)
- Modify: `evaluations/tests/test_parameter_parity.py`

**Interfaces:**
- Produces: `MIT_UserParameters::floating_base_weight` (double, default 50.0).
  `MdlRLLocomotionState::loadFloatingBaseWeight_()` keeps its name and return
  type (`float`) but reads the shared knob, still allowing an
  `[rl_command_source] floating_base_weight` override. Task 8 logs it.

- [ ] **Step 1: Write the failing test**

Append to `evaluations/tests/test_parameter_parity.py`:

```python
FLOATING_BASE_WEIGHT = 50.0


def test_floating_base_weight_is_shared_and_equal():
    """Separable by design, but it must be EQUAL whenever the two are compared."""
    baseline = configscan.read_config(DEFAULT_DIR / "control_params.toml")
    assert baseline["user_parameters"]["floating_base_weight"] == FLOATING_BASE_WEIGHT
    rl = _shared("envpool.toml")
    effective = rl.get("rl_command_source", {}).get(
        "floating_base_weight",
        rl["user_parameters"]["floating_base_weight"],
    )
    assert effective == FLOATING_BASE_WEIGHT, (
        f"envpool.toml resolves floating_base_weight={effective}, "
        f"but the baseline uses {FLOATING_BASE_WEIGHT}"
    )


def test_floating_base_weight_is_not_hardcoded():
    states = (REPO / "src/supervisor/SupervisorStates.cc").read_text()
    assert "setFloatingBaseWeight(1000.0f)" not in states
    assert "setFloatingBaseWeight(50.0f)" not in states
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py -k floating -q
```

Expected: 2 failures — the key is absent from `control_params.toml`, and
`envpool.toml` still resolves 1000.0.

- [ ] **Step 3: Add the parameter**

In `include/control/ControlParams.hh`, after `body_height`:

```cpp
  // SEPARABLE (see the parity spec): this is a legitimate tuning knob and may
  // differ between training and inference. It must nonetheless be EQUAL across
  // controllers in any run whose results are compared, and the value must be
  // reported alongside those results.
  //
  // Weight on relaxing the floating-base acceleration in the WBIC QP, against
  // W_rf = 1 on deviating from the commanded foot forces. High values make the
  // QP discard Fr_des to hold base acceleration -- at 1000 the RL policy's
  // vertical force command reached the robot with a gain of 0.02.
  double floating_base_weight = 50.0;
```

In `src/modules/MdlControlParams.cc`, after the `body_height` read:

```cpp
    _userParams.floating_base_weight = user.getDouble(
        "floating_base_weight", _userParams.floating_base_weight);
```

In `config/default/control_params.toml`, after `body_height`:

```toml
# [active] SEPARABLE but compared-equal. WBIC QP weight on relaxing
# floating-base acceleration, against W_rf = 1 on the commanded foot forces.
# May differ between training and inference; must be equal across controllers
# in any compared run, and reported with the results.
floating_base_weight = 50.0
```

- [ ] **Step 4: Read it in both locomotion states**

In `src/supervisor/SupervisorStates.cc`, `LocomotionState::onEnter`:

```cpp
void LocomotionState::onEnter() {
  if (_wbic_module) {
    _wbic_module->setFloatingBaseWeight(floatingBaseWeight_());
    _wbic_module->clearCommand();
  }
  resetMpcCache_();
}
```

and `RLLocomotionState::onEnter`:

```cpp
void RLLocomotionState::onEnter() {
  if (_wbic_module) {
    _wbic_module->setFloatingBaseWeight(floatingBaseWeight_());
    _wbic_module->clearCommand();
  }
  _initialized = false;
  _v_body_des.setZero();
}
```

`_user_params` and `_has_user_params` are already protected members of the
common base `SupervisorState` (`include/supervisor/SupervisorStates.hh:94,98`),
and both states derive from it, so one helper serves both. Declare it in the
protected section of `SupervisorState`:

```cpp
  float floatingBaseWeight_() const;
```

and implement it in `src/supervisor/SupervisorStates.cc`:

```cpp
float SupervisorState::floatingBaseWeight_() const {
  if (_has_user_params) {
    return static_cast<float>(_user_params.floating_base_weight);
  }
  return static_cast<float>(MIT_UserParameters().floating_base_weight);
}
```

`MIT_UserParameters` is unqualified here because
`include/parameters/MIT_UserParameters.h`, already included by
`SupervisorStates.hh`, does `using quadruped::MIT_UserParameters;`.

Also delete the `_reset_body_height` / `_filtered_body_height` assignments left
in `RLLocomotionState::onEnter` by Task 5, and the matching members in
`include/supervisor/SupervisorStates.hh:181-182`.

In `src/modules/MdlRLLocomotionState.cc`, make `loadFloatingBaseWeight_()`
default to the shared value while still honouring an explicit override:

```cpp
float MdlRLLocomotionState::loadFloatingBaseWeight_() {
  const auto* user_params = _control_params ? _control_params->userParams()
                                            : nullptr;
  if (user_params) {
    _floating_base_weight =
        static_cast<float>(user_params->floating_base_weight);
  }
  if (!_mgr) return _floating_base_weight;
  rtcore::ConfigTable cfg;
  if (!_mgr->getConfigTable("rl_command_source", cfg)) {
    return _floating_base_weight;
  }
  // An explicit [rl_command_source] entry still wins -- this parameter is
  // separable, so a training run may deliberately differ.
  _floating_base_weight = static_cast<float>(
      cfg.getDouble("floating_base_weight", _floating_base_weight));
  return _floating_base_weight;
}
```

Change the member default in `include/modules/MdlRLLocomotionState.hh:56` from
`1000.0f` to `50.0f`.

- [ ] **Step 5: Drop the override from envpool.toml**

In `config/robots/sim/envpool.toml`, delete the `floating_base_weight = 1000.0`
line from `[rl_command_source]` and its now-stale comment block, replacing them
with:

```toml
# floating_base_weight is inherited from control_params.toml (50.0). Override
# it here only for a deliberate experiment, and record the value with the
# results -- see docs/superpowers/specs/2026-08-18-controller-parity-design.md.
```

Leave `config/robots/sim/envpool_fbw*.toml` alone: those exist to override this
knob, which is still legal.

- [ ] **Step 6: Build and test**

```bash
(cd build && cmake .. && cmake --build . && cmake --install .) \
  && ctest --test-dir build --output-on-failure
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Expected: build clean, 2/2 ctest pass, all pytest pass.

- [ ] **Step 7: Commit**

```bash
git add include/control/ControlParams.hh src/modules/MdlControlParams.cc \
        config/default/control_params.toml config/robots/sim/envpool.toml \
        include/supervisor/SupervisorStates.hh src/supervisor/SupervisorStates.cc \
        include/modules/MdlRLLocomotionState.hh src/modules/MdlRLLocomotionState.cc \
        evaluations/tests/test_parameter_parity.py
git commit -m "fix: read the floating-base weight from config, 50 for both"
```

---

### Task 7: Control-rate parity at 500 Hz

The native pipeline runs at rtcore's 1 ms default; the RL pipeline sets 2 ms
from the MuJoCo timestep. Make the model the single source of truth for both.

**Files:**
- Modify: `models/go2/scene.xml` (add `<option>`)
- Modify: `src/supervisor/main.cc:101-118`
- Modify: `evaluations/tests/test_parameter_parity.py`

**Interfaces:**
- Consumes: `simHWGetStepPeriod(MdlSimDriver*)` from
  `include/hardware/SimHW.hh`, already used by `RLPipelineRuntime`.
- Produces: nothing new; both pipelines end up with
  `ModuleManager::getStepPeriod() == 2000` microseconds.

- [ ] **Step 1: Write the failing test**

Append to `evaluations/tests/test_parameter_parity.py`:

```python
import xml.etree.ElementTree as ET

TIMESTEP_S = 0.002


def test_model_declares_its_timestep():
    """Both pipelines derive their control period from this; never inherit it."""
    root = ET.parse(MODEL_DIR / "scene.xml").getroot()
    options = [o.get("timestep") for o in root.iter("option") if o.get("timestep")]
    assert options, "scene.xml does not declare <option timestep=...>"
    assert float(options[0]) == TIMESTEP_S


def test_native_pipeline_derives_its_step_period():
    main = (REPO / "src/supervisor/main.cc").read_text()
    assert "simHWGetStepPeriod" in main, (
        "main.cc does not derive the step period from the model, so the native "
        "pipeline silently runs at rtcore's 1 ms default"
    )
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python3 -m pytest evaluations/tests/test_parameter_parity.py -k "timestep or step_period" -q
```

Expected: 2 failures.

- [ ] **Step 3: Declare the timestep in the model**

In `models/go2/scene.xml`, immediately after the `<compiler .../>` line:

```xml
  <!-- Control and integration period for BOTH pipelines: the native supervisor
       and RLPipelineRuntime each call simHWGetStepPeriod() and adopt this. -->
  <option timestep="0.002" />
```

- [ ] **Step 4: Derive the native step period from the model**

In `src/supervisor/main.cc`, replace the commented-out `setStepPeriod` line
(line 117) and wire the driver in after `initHardware(&mm)`:

```cpp
  initHardware( &mm );

  // Adopt the model's timestep as the module period, exactly as
  // RLPipelineRuntime does, so the two pipelines cannot diverge in control
  // rate. Without this the native path silently keeps rtcore's 1 ms default
  // while the RL path runs at the model's 2 ms.
  MdlSimDriver* sim_driver = simHWGetDriver( &mm );
  if (sim_driver) {
    const rtcore::CLOCK sim_period = simHWGetStepPeriod( sim_driver );
    if (sim_period > 0) {
      mm.setStepPeriod( sim_period );
      simHWSetPeriod( sim_driver, mm.getStepPeriod() );
    }
  }
```

Add `#include "hardware/SimHW.hh"` to `main.cc` if it is not already included.
Delete the stale commented line at 117.

- [ ] **Step 5: Build and verify the rate changed**

```bash
(cd build && cmake .. && cmake --build . && cmake --install .) \
  && ctest --test-dir build --output-on-failure
python3 -m pytest evaluations/tests/test_parameter_parity.py -q
```

Then confirm the live sample period:

```bash
cd evaluations && python3 run.py sweep --controllers B --dirs down --impulse 4 \
  --runs 1 --trace-runs 1 --run-dir ratecheck && cd ..
python3 -c "
import csv
rows = list(csv.DictReader(open(
    'evaluations/results/ratecheck/wbic/down_04Ns/trace_run01.csv')))
t = [float(r['time']) for r in rows]
dt = [round(b - a, 6) for a, b in zip(t, t[1:])]
print('modal sample period:', max(set(dt), key=dt.count))
"
```

Expected: `modal sample period: 0.002`. Before this task it was `0.001`.

- [ ] **Step 6: Commit**

```bash
git add models/go2/scene.xml src/supervisor/main.cc \
        evaluations/tests/test_parameter_parity.py
git commit -m "fix: derive both pipelines' control period from the model"
```

---

### Task 8: Runtime parity check

Static tests cover what the files declare. This covers what the two runtimes
actually resolved — the failure mode that produced this whole plan.

**Files:**
- Modify: `src/modules/MdlControlParams.cc` (`_registerLogs` / startup print)
- Modify: `src/supervisor/main.cc` (call the dump)
- Modify: `src/core/RLPipelineRuntime.cc` (call the dump)
- Create: `evaluations/parity_check.py`
- Create: `evaluations/tests/test_parity_check.py`

**Interfaces:**
- Consumes: `configscan.read_config` (Task 1); `MIT_UserParameters` fields
  `contact_mu`, `body_height`, `floating_base_weight` (Tasks 4-6).
- Produces: `MdlControlParams::dumpEffectiveParameters(std::ostream&)` writing
  one `PARITY <key>=<value>` line per shared parameter;
  `parity_check.parse_parity_lines(text) -> dict[str, str]` and
  `parity_check.compare(baseline, proposed) -> list[str]` returning
  human-readable mismatch descriptions (empty when in parity).

- [ ] **Step 1: Write the failing test for the parser and comparator**

Create `evaluations/tests/test_parity_check.py`:

```python
from evaluations import parity_check


def test_parse_ignores_unrelated_output():
    text = "\n".join([
        "** Entering main loop...",
        "PARITY max_torque=23.700 23.700 45.430",
        "PARITY contact_mu=0.450",
        "some other log line",
    ])
    assert parity_check.parse_parity_lines(text) == {
        "max_torque": "23.700 23.700 45.430",
        "contact_mu": "0.450",
    }


def test_compare_reports_every_shared_mismatch():
    baseline = {"contact_mu": "0.450", "body_height": "0.320", "step_period_us": "2000"}
    proposed = {"contact_mu": "0.450", "body_height": "0.360", "step_period_us": "1000"}
    problems = parity_check.compare(baseline, proposed)
    assert len(problems) == 2
    assert any("body_height" in p for p in problems)
    assert any("step_period_us" in p for p in problems)


def test_compare_is_silent_when_in_parity():
    same = {"contact_mu": "0.450", "body_height": "0.320"}
    assert parity_check.compare(same, dict(same)) == []


def test_compare_flags_a_missing_key():
    problems = parity_check.compare({"contact_mu": "0.450"}, {})
    assert len(problems) == 1
    assert "contact_mu" in problems[0]


def test_separable_keys_never_fail():
    baseline = {"contact_mu": "0.450", "floating_base_weight": "50.000"}
    proposed = {"contact_mu": "0.450", "floating_base_weight": "10.000"}
    assert parity_check.compare(baseline, proposed) == []
```

- [ ] **Step 2: Run it to verify it fails**

```bash
python3 -m pytest evaluations/tests/test_parity_check.py -q
```

Expected: collection error — `No module named 'evaluations.parity_check'`.

- [ ] **Step 3: Write the parity checker**

Create `evaluations/parity_check.py`:

```python
#!/usr/bin/env python3
"""parity_check.py — verify both pipelines resolved the same shared parameters.

The static test (tests/test_parameter_parity.py) checks what the config files
declare. This checks what the two runtimes actually loaded, which is the defect
class that motivated it: the RL pipeline used to load only envpool.toml, so
every WBIC gain silently fell back to a compiled default.

Usage:
    python3 evaluations/parity_check.py                  # run both, compare
    python3 evaluations/parity_check.py --baseline a.log --proposed b.log
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

EVAL_DIR = Path(__file__).resolve().parent
QUADCONTROL_DIR = EVAL_DIR.parent
CONTAINER = "envpool-dev"

PARITY_RE = re.compile(r"^PARITY\s+([A-Za-z0-9_]+)=(.*)$")

# Must be identical in both pipelines. A difference here is a defect.
SHARED_KEYS = [
    "max_torque",
    "contact_mu",
    "body_height",
    "Kp_body", "Kd_body",
    "Kp_ori", "Kd_ori",
    "Kp_foot", "Kd_foot",
    "Kp_joint", "Kd_joint",
    "step_period_us",
]

# Reported side by side, never a failure. See the parity spec's classification.
SEPARABLE_KEYS = [
    "floating_base_weight",
    "control_mode",
]


def parse_parity_lines(text: str) -> Dict[str, str]:
    """Extract `PARITY key=value` lines from a runtime's stdout."""
    found: Dict[str, str] = {}
    for line in text.splitlines():
        match = PARITY_RE.match(line.strip())
        if match:
            found[match.group(1)] = match.group(2).strip()
    return found


def compare(baseline: Dict[str, str], proposed: Dict[str, str]) -> List[str]:
    """Return one message per SHARED mismatch. Empty means parity holds."""
    problems: List[str] = []
    for key in SHARED_KEYS:
        in_baseline = baseline.get(key)
        in_proposed = proposed.get(key)
        if in_baseline is None and in_proposed is None:
            continue
        if in_baseline is None or in_proposed is None:
            problems.append(
                f"{key}: baseline={in_baseline!r} proposed={in_proposed!r} "
                f"(one pipeline did not report it)"
            )
        elif in_baseline != in_proposed:
            problems.append(
                f"{key}: baseline={in_baseline} proposed={in_proposed}"
            )
    return problems


def report_separable(baseline: Dict[str, str], proposed: Dict[str, str]) -> None:
    for key in SEPARABLE_KEYS:
        left, right = baseline.get(key, "-"), proposed.get(key, "-")
        marker = "  " if left == right else "* "
        print(f"  {marker}{key}: baseline={left} proposed={right}")


def _run_baseline() -> str:
    """One no-force episode on the host binary; returns its combined output."""
    override = 'external_force_enable = false\n'
    proc = subprocess.run(
        ["./sim.sh", "-c", override],
        cwd=str(QUADCONTROL_DIR / "bin"),
        capture_output=True, timeout=120,
    )
    return proc.stdout.decode(errors="replace") + proc.stderr.decode(errors="replace")


def _run_proposed(model: str) -> str:
    """One no-force episode in the container; returns its combined output."""
    inner = (
        f"python3 -u {EVAL_DIR}/core/_rl_eval.py --runs 1 --seed 42 "
        f"--trace-runs 0 --model {model} --out /tmp/parity"
    )
    proc = subprocess.run(
        ["docker", "exec", CONTAINER, "bash", "-lc", inner],
        capture_output=True, timeout=300,
    )
    return proc.stdout.decode(errors="replace") + proc.stderr.decode(errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path,
                        help="read baseline output from a file instead of running it")
    parser.add_argument("--proposed", type=Path,
                        help="read proposed output from a file instead of running it")
    parser.add_argument("--model", default="/app/envpool/data/alpha/quadruped_ppo_model.zip",
                        help="policy used for the proposed run")
    args = parser.parse_args()

    baseline_text = (args.baseline.read_text() if args.baseline else _run_baseline())
    proposed_text = (args.proposed.read_text() if args.proposed else _run_proposed(args.model))

    baseline = parse_parity_lines(baseline_text)
    proposed = parse_parity_lines(proposed_text)

    if not baseline or not proposed:
        print("error: one pipeline emitted no PARITY lines; is the build current?",
              file=sys.stderr)
        return 2

    problems = compare(baseline, proposed)
    print("separable parameters (informational):")
    report_separable(baseline, proposed)

    if problems:
        print("\nPARITY FAILED — shared parameters differ:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    print(f"\nparity OK — {len(SHARED_KEYS)} shared parameters match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
python3 -m pytest evaluations/tests/test_parity_check.py -q
```

Expected: 5 passed.

- [ ] **Step 5: Emit the PARITY lines from the runtime**

In `src/modules/MdlControlParams.cc`, add a public method that both pipelines
call once after config load:

```cpp
void MdlControlParams::dumpEffectiveParameters(std::ostream& out) const {
  const auto& c = _controlParams;
  const auto& u = _userParams;
  auto vec3 = [&out](const char* name, const Vec3<double>& v) {
    out << "PARITY " << name << "=" << std::fixed << std::setprecision(3)
        << v[0] << " " << v[1] << " " << v[2] << "\n";
  };
  vec3("max_torque", c.max_torque);
  out << "PARITY contact_mu=" << std::fixed << std::setprecision(3)
      << u.contact_mu << "\n";
  out << "PARITY body_height=" << u.body_height << "\n";
  vec3("Kp_body", u.Kp_body);
  vec3("Kd_body", u.Kd_body);
  vec3("Kp_ori", u.Kp_ori);
  vec3("Kd_ori", u.Kd_ori);
  vec3("Kp_foot", u.Kp_foot);
  vec3("Kd_foot", u.Kd_foot);
  vec3("Kp_joint", u.Kp_joint);
  vec3("Kd_joint", u.Kd_joint);
  out << "PARITY floating_base_weight=" << u.floating_base_weight << "\n";
  out << "PARITY control_mode=" << c.control_mode << "\n";
  out.flush();
}
```

Declare it in `include/modules/MdlControlParams.hh` and add
`#include <iomanip>` and `#include <ostream>` to the `.cc`.

The step period is owned by the manager, not the params module, so emit it
where each pipeline sets it. In `src/supervisor/main.cc`, right after the
`setStepPeriod` block from Task 7:

```cpp
  std::cout << "PARITY step_period_us=" << mm.getStepPeriod() << std::endl;
```

and in `src/core/RLPipelineRuntime.cc`, after `simHWSetPeriod(...)`:

```cpp
  if (options_.env_id == 0) {
    std::cout << "PARITY step_period_us=" << module_manager_.getStepPeriod()
              << std::endl;
  }
```

Call the dump once from each pipeline after the modules are created — in
`main.cc` after `ActivateCoreModules(&mm)`, and in
`RLPipelineRuntime::createPipelineModules_()` at the end, guarded by
`options_.env_id == 0`:

```cpp
  if (control_params_ && options_.env_id == 0) {
    control_params_->dumpEffectiveParameters(std::cout);
  }
```

- [ ] **Step 6: Build and run the real check**

```bash
(cd build && cmake .. && cmake --build . && cmake --install .) \
  && ctest --test-dir build --output-on-failure
python3 evaluations/parity_check.py
```

Expected: `parity OK — 12 shared parameters match`, exit status 0, with the
separable block showing `floating_base_weight` and `control_mode` (the latter
legitimately differing: 0 vs 5).

If it reports a mismatch, that is a real defect from Tasks 1-7 — fix it before
continuing rather than relaxing the check.

- [ ] **Step 7: Commit**

```bash
git add evaluations/parity_check.py evaluations/tests/test_parity_check.py \
        include/modules/MdlControlParams.hh src/modules/MdlControlParams.cc \
        src/supervisor/main.cc src/core/RLPipelineRuntime.cc
git commit -m "test: add a runtime parity check across both pipelines"
```

---

### Task 9: Re-validation and the Beta training run

Operational, not code. Long-running — hours to days. Do not start it until
Tasks 1-8 are committed and `parity_check.py` exits 0.

**Files:**
- Modify: `evaluations/core/controllers.py` (add the `Beta` key)
- Create: `evaluations/analysis/beta_parity_revalidation.md`

**Interfaces:**
- Consumes: `resolve_controllers(spec, ...)` from
  `evaluations/core/controllers.py`.
- Produces: `Controller("Beta", "rl", "rl_Beta", ..., DEFAULT_BETA_MODEL, GAIT_PERIOD_BETA)`.

- [ ] **Step 1: Confirm the Alpha regression before changing anything further**

Alpha's sweep lives on another machine. Copy
`evaluations/results/<alpha_run>/` across, then check whether the down-cliff
reproduces for Alpha as it did for X:

```bash
python3 - <<'EOF'
import csv
from pathlib import Path
run = Path("evaluations/results/<alpha_run>")
for controller in sorted(p.name for p in run.iterdir() if p.is_dir()):
    for cell in sorted((run / controller).glob("down_*Ns")):
        rows = list(csv.DictReader(open(cell / "summary.csv")))
        alive = sum(int(float(r["survived"])) for r in rows)
        print(f"{controller:8s} {cell.name:12s} {alive}/{len(rows)}")
EOF
```

Record the result in `evaluations/analysis/beta_parity_revalidation.md`. If
Alpha does *not* show the cliff, say so — the fixes still stand on their own
merits, but the headline claim in the spec must be narrowed to X.

- [ ] **Step 2: Re-run the floating-base-weight sweep**

The old sweep predates the corrected `Kd_body` and control rate, so its
results do not transfer.

```bash
cd evaluations
for w in 1 10 50 100; do
  QC_RL_BASE_CONFIG=envpool_fbw${w}.toml python3 run.py sweep \
    --controllers B,X --dirs down,fwd --impulse 20,28,36 --runs 10 \
    --run-dir fbw_reval_${w}
done
cd ..
```

Create the missing `envpool_fbw50.toml` alongside the existing ones:

```toml
%include envpool.toml

[rl_command_source]
floating_base_weight = 50.0
```

Pick one value and apply it to both controllers. Record the choice and the
survival numbers in `beta_parity_revalidation.md`.

- [ ] **Step 3: Train Beta**

Use the chosen weight. Train under `envpool_train_Beta1.toml` (now an overlay, so
it inherits every corrected shared parameter):

```bash
docker exec envpool-dev bash -lc \
  'cd /app/envpool && python3 examples/train.py \
     --sim-config /app/quadcontrol/config/robots/sim/envpool_train_Beta1.toml \
     --output data/260818_beta'
```

Confirm before the run starts that the policy sees the corrected environment:

```bash
docker exec envpool-dev bash -lc \
  'grep -E "PARITY (max_torque|contact_mu|body_height|step_period_us)" /tmp/train.log'
```

Expected: `max_torque=23.700 23.700 45.430`, `contact_mu=0.450`,
`body_height=0.320`, `step_period_us=2000`.

- [ ] **Step 4: Register Beta in the harness**

In `evaluations/core/controllers.py`, add alongside the existing entries:

```python
DEFAULT_BETA_MODEL = "/app/envpool/data/260818_beta/quadruped_ppo_model.zip"

# Measured from MdlStateEstimator_contact rising edges on the settled,
# undisturbed gait. The pre-parity GAIT_PERIOD_* values do NOT transfer: the
# 1 kHz -> 500 Hz change alters the gait timing. Re-measure before use.
GAIT_PERIOD_BETA = 0.0    # TODO: fill in from Step 5 before running any sweep
```

and in `LABELS`, `LABELS_THESIS`, and `resolve_controllers`:

```python
LABELS["Beta"] = "Beta: RL over WBIC (parity-corrected)"
LABELS_THESIS["Beta"] = "Proposed (RL-over-WBIC)"
```

```python
        elif k == "BETA":
            out.append(Controller("Beta", "rl", "rl_Beta", LABELS["Beta"],
                                  beta_model or DEFAULT_BETA_MODEL,
                                  GAIT_PERIOD_BETA))
```

- [ ] **Step 5: Measure Beta's gait period**

```bash
cd evaluations && python3 run.py sweep --controllers Beta --dirs fwd \
  --impulse 0 --runs 1 --trace-runs 1 --run-dir beta_gait && cd ..
python3 -c "
import csv
rows = list(csv.DictReader(open(
    'evaluations/results/beta_gait/rl_Beta/noforce/trace_run01.csv')))
t = [float(r['MdlSimDriver_sim_time']) for r in rows]
c = [float(r['MdlStateEstimator_contact[0]']) for r in rows]
edges = [t[i] for i in range(1, len(c)) if c[i] > 0.5 >= c[i-1] and t[i] > 8.0]
periods = [round(b - a, 4) for a, b in zip(edges, edges[1:])]
print('rising edges:', len(edges), 'periods:', periods[:8])
"
```

Set `GAIT_PERIOD_BETA` to the modal period. Do the same for `B` and confirm it
is still 0.5400; if the 500 Hz change moved it, update `GAIT_PERIOD_WBIC` too.

- [ ] **Step 6: Run the full comparison sweep**

```bash
cd evaluations && python3 run.py sweep --controllers B,Beta \
  --dirs fwd,back,left,right,up,down \
  --impulse 4,8,12,16,20,24,28,36 --runs 25 --run-dir beta_vs_wbic && cd ..
python3 evaluations/journal_metrics.py --run beta_vs_wbic
python3 evaluations/j50.py --run beta_vs_wbic
```

- [ ] **Step 7: Write up the result**

In `evaluations/analysis/beta_parity_revalidation.md`, record: the Alpha
regression from Step 1, the chosen `floating_base_weight` and its evidence,
the parity-check output, and the new `down` survival curve against the
16/16 -> 0/16 cliff that motivated the work. State plainly whether the cliff
survived the fixes.

- [ ] **Step 8: Commit**

```bash
git add evaluations/core/controllers.py evaluations/analysis/beta_parity_revalidation.md \
        config/robots/sim/envpool_fbw50.toml
git commit -m "eval: register the Beta controller and record the parity re-validation"
```

---

## Notes for the executor

- **Tasks 1, 1b and 2-8 are code and must be done in order.** Task 2 makes the shared
  knobs from Tasks 4-6 reach the RL pipeline at all; landing them first would
  leave the RL path silently on compiled defaults and the tests would pass for
  the wrong reason.
- **Every existing result set is superseded.** `full_3way`, `symmetry_v2` and
  the Alpha sweep were produced under mismatched conditions. Do not merge
  pre-fix and post-fix data.
- **Every saved policy is invalid**, Alpha included. Alpha stays citable for
  the current msc-thesis draft until Beta's sweep completes.
- The `envpool-dev` container must be running for anything touching the RL
  path. Start it with the command in Task 2 Step 5.
- If a step's expected output does not appear, stop and report rather than
  adjusting the test to match the code.
