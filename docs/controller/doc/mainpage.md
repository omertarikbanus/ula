# controller: behavioral control software for quadruped robots

## Overview

This repository contains software for controlling dynamic behaviors
for quadruped robots. It uses the rtrobot real-time control framework
and provides the following components:

- Hardware layer implementation for  "physical" and "simulated" quadruped robot instances
- MdlSimDriver module interfacing with a MuJoCo simulation environment to send
  motor commands and retrieve system states
- The QuadrupedKinematics utility class to implement forward and inverse
  kinematics and Jacobian computations for a common class of quadruped robots.
- The MdlLegControl module for joint-level or task-level
  control of individual legs
- An example MdlDrawSquare module as a simple example of a behavioral controller
  module, coordinating the motion of all four legs

## Compilation

The controller builds with Bazel from the repository root, together with the
rest of the tree. The targets live in `src/controller/BUILD.bazel`
(`//src/controller:simulation`, `//src/controller:robot`, the libraries they
link, and the C++ tests). Bazel itself runs in the dev container:

```bash
make controller     # builds simulation + robot with Bazel and installs them
make test           # bazel test //...
```

`make controller` installs `simulation`, `robot`, `sim.sh` and `robot.sh`
(tracked in `src/controller/scripts/`) into `src/controller/bin/`. The scripts
set three environment variables, `CONFIG_DIR`, `VERSION_DIR` and `ROBOT_DIR`,
which the executables use to search the extended TOML configuration files
through `ConfigInput::addDirectoryLast()`:

- `CONFIG_DIR` is set to `$PWD/../config/default`, so run the scripts from
  `bin/`; it contains
  configuration files common to all robot versions and instances.
- `VERSION_DIR` is set to a subdirectory of `../config/versions` (e.g.
  `versions/sim` or `versions/robotv1`) and contains configuration files
  differentiated by the version of the robot: morphology, weight distribution,
  available components, etc.
- `ROBOT_DIR` is set to a subdirectory of `../config/robots` (e.g. `robots/sim`
  or `robots/robotv1r1`) and contains configuration files specific to a
  particular instance of a robot version (e.g. calibration and simulation
  overrides).

If these environment variables are not set, the executables exit with errors
indicating that the configuration files cannot be opened.

Both `simulation` and `robot` support the following options:

```
Usage: ./simulation [OPTIONS]
Options:
  -c, --config TOML_STRING  Specify configuration string to be appended
  -h, --help                Show this help message and exit
```

The options append TOML overrides to the default files. For example, override
gravity for the simulation with:

```bash
./sim.sh -c "simulation.gravity = [0, 0, 0]"
```

or run the simulation headless with:

```bash
./sim.sh -c "simulation.headless = true"
```

Additional configuration files can be included with:

```bash
./sim.sh -c "%include configoverride.toml"
```

Multiple lines can be passed in one option with `$'...'`:

```bash
./sim.sh -c $'simulation.framerate=60\nsimulation.gravity=[0,0,-9.81]'
```

or equivalently with repeated `-c` options.

## Debugging

Bazel builds optimized by default (`.bazelrc` sets `--compilation_mode=opt`).
A debug build with symbols is:

```bash
bazel build -c dbg --jobs=6 //src/controller:simulation //src/controller:robot
```

Note that **optimized builds are required for real-time simulation**; a debug
build is too slow for closed-loop operation. Sanitizer flags are not wired into
the Bazel configuration; add `--copt`/`--linkopt` flags explicitly if you need
an ASAN build for a specific investigation.
