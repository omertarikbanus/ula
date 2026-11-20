# controller: behavioral control software for quadruped robots

## Overview

This repository contains software for controlling dynamic behaviors
for quadruped robots. It uses the rtrobot real-time control framework
and provides the following components:

- Hardware layer implementation for  "physical" and "simulated" quadruped robot instances
- MdlSimDriver module interfacing with a MuJoCo simulation environment to send
  motor commands and retrieve system states

## Compilation

The controller builds with Bazel from the repository root, together with the
rest of the tree. The targets live in `src/controller/BUILD.bazel`
(`//src/controller:simulation`, the libraries it
links, and the C++ tests). Bazel itself runs in the dev container:

```bash
make controller     # builds the simulation with Bazel and installs it
make test           # bazel test //...
```

`make controller` installs `simulation` and `sim.sh`
(tracked in `src/controller/scripts/`) into `src/controller/bin/`. The script
sets three environment variables, `CONFIG_DIR`, `VERSION_DIR` and `ROBOT_DIR`,
which the executable uses to search the extended TOML configuration files
through `ConfigInput::addDirectoryLast()`:

- `CONFIG_DIR` is set to `$PWD/../config/default`, so run the script from
  `bin/`; it contains
  configuration files common to all robot versions and instances.
- `VERSION_DIR` is set to a subdirectory of `../config/versions` (e.g.
  `versions/sim`) and contains configuration files
  differentiated by the version of the robot: morphology, weight distribution,
  available components, etc.
- `ROBOT_DIR` is set to a subdirectory of `../config/robots` (e.g. `robots/sim`) and contains configuration files specific to a
  particular instance of a robot version (e.g. calibration and simulation
  overrides).

If these environment variables are not set, the executable exits with errors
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
bazel build -c dbg --jobs=6 //src/controller:simulation
```

Note that **optimized builds are required for real-time simulation**; a debug
build is too slow for closed-loop operation. Sanitizer flags are not wired into
the Bazel configuration; add `--copt`/`--linkopt` flags explicitly if you need
an ASAN build for a specific investigation.
