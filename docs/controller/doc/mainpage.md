# quadcontrol: Behavioral control software for quadruped robots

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

This repository uses cmake for its build process. As such, compilation
is best done in a separate build directory with:

```bash
export RTROBOT_DIR=$HOME/rtrobot
cd ~/quadcontrol
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --target install --parallel $(nproc)
```

Note that you may need to change the `RTROBOT_DIR` definition to where
you have compiled your rtrobot libraries.  Upon successful
compilation, the `lib` directory should contain the `quadruped`
library, whereas the `bin` directory should contain two executables,
`robot` and `simulation`, containing supervisory code to be executed
on the physical and the simulated robot instances,
respectively. Following compilation, the resulting executables can be
run with

```
cd ~/quadcontrol/bin
./sim.sh
./robot.sh
```

The scripts `sim.sh` and `robot.sh` set three environment variables,
`CONFIG_DIR`, `VERSION_DIR` and `ROBOT_DIR`, which are used by the
example code to configure search paths for the extended TOML
configuration files through the ConfigInput::addDirectoryLast()
method:

- `CONFIG_DIR` is set to `../config/default` (relative to `bin/`) and
  contains configuration files common to all robot versions
  and instances.
- `VERSION_DIR` is set to a subdirectory of `../config/versions`
  (e.g., `versions/sim` or `versions/robotv1`) and contains
  configuration files differentiated by the version of the robot
  corresponding to a particular morphology, weight distribution,
  available components, etc.
- `ROBOT_DIR` is set to a subdirectory of `../config/robots`
  (e.g., `robots/sim` or `robots/robotv1r1`) and contains
  configuration files specific to a particular instance of a robot
  version (e.g., calibration and simulation overrides).
  
If these environment variables are not set, the example executables
will exit with errors indicating that various configuration files
cannot be opened.

Both executables, `simulation` and `robot`, support the following options:
```
Usage: ./simulation [OPTIONS]
Options:
  -c, --config TOML_STRING  Specify configuration string to be appended
  -h, --help                Show this help message and exit
```

In particular, these example executable allow the user to supply additional 
configuration TOML strings to override configuration entries in the default 
files described above. For example, it is possible to override the gravity setting for the simulation with:

```
./sim.sh -c "simulation.gravity = [0, 0, 0]"
```

or, run the simulation in headless mode with

```
./sim.sh -c "simulation.headless = true"
```

You can also include additional configuration files with

```
./sim.sh -c "%include configoverride.toml"
```

Finally, if you want to include multiple lines of TOML configuration within a single option, you can use newline characters `\n` within the `$'...'` format as

```
./sim.sh -c $'simulation.framerate=60\nsimulation.gravity=[0,0,-9.81]'
```

as well as equivalently using multiple configuration statements as

```
./sim.sh -c "simulation.framerate=60" -c "simulation.gravity=[0,0,-9.81]"
```

## Debugging

Debugging builds can be enabled in CMake, though note that **Release
mode is required for real-time simulation** (Debug is too slow):

```bash
cd ~/quadcontrol/build
cmake -DCMAKE_BUILD_TYPE=Debug ..
cmake --build . --target install --parallel $(nproc)
```

which will turn off optimizations and result in debugging symbols
being included in the final executable. We also support compilation
with the Address Sanitizer (ASAN) with the following option:

```bash
cd ~/quadcontrol/build
cmake -DDEBUG_ASAN=ON ..
cmake --build . --target install --parallel $(nproc)
```

which will generate libraries and executables with address
sanitization enabled. When the program exits, issues identified by the
address sanitizer will be printed out.  See
https://github.com/google/sanitizers/wiki/addresssanitizer for more
information.
