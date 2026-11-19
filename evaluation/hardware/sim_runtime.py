"""Simulator side of the Go2 loopback harness: locating the Bazel-built
unitree_mujoco binary, preparing its runtime directory, and the virtual X
display it renders to.

The runtime directory lives under the gitignored data/loopback/sim/ and never
touches the third-party/unitree_mujoco submodule:

  bin/unitree_mujoco     copy of the Bazel-built simulator
  lib/                   symlinks to the SDK's DDS libraries (the binary's
                         runpath is $ORIGIN/../lib)
  config.yaml            domain, interface and scene (read from <bin>/..)
  model/go2.xml, assets  symlinks to the submodule's Go2 model
  model/scene_*.xml      the harness scenes (evaluation/hardware/scenes)
  model/go2_track.xml    go2.xml plus a tracking camera on base_link
"""

import os
import platform
import shutil
import subprocess

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SUBMODULE = os.path.join(ROOT, "third-party", "unitree_mujoco")
GO2_MODEL = os.path.join(SUBMODULE, "unitree_robots", "go2")
SDK_LIB = os.path.join(ROOT, "third-party", "unitree_sdk2", "thirdparty",
                       "lib", platform.machine())
DDS_LIBS = ("libddsc.so.0", "libddscxx.so.0")
SCENES = os.path.join(HERE, "scenes")
RUNTIME = os.path.join(ROOT, "data", "loopback", "sim")

SIM_TARGET = "@unitree_mujoco//:unitree_mujoco"
DOMAIN_ID = 1
INTERFACE = "lo"
SCENE = "scene_track.xml"

# Inserted after the base_link body of go2.xml; the viewer starts on it
# (scene_track.xml) so screenshots keep the robot in frame while it walks.
TRACK_CAMERA = ('      <camera name="track" mode="trackcom" pos="-1.2 -1.6 0.6" '
                'xyaxes="0.8 -0.6 0 0.172 0.230 0.957" fovy="50"/>')
BASE_LINK = '<body name="base_link"'


def build_simulator():
    """Build the simulator with Bazel; returns the path of the binary."""
    subprocess.run(["bazel", "build", SIM_TARGET],
                   cwd=ROOT, check=True)
    out = subprocess.run(["bazel", "cquery", "--output=files", SIM_TARGET],
                         cwd=ROOT, check=True, capture_output=True, text=True)
    return os.path.join(ROOT, out.stdout.strip().splitlines()[-1])


def _go2_track_xml():
    """go2.xml with the tracking camera; fails if the anchor moved (a
    silently camera-less model would only show in the screenshots)."""
    lines = []
    injected = False
    with open(os.path.join(GO2_MODEL, "go2.xml")) as f:
        for line in f:
            lines.append(line)
            if BASE_LINK in line:
                lines.append(TRACK_CAMERA + "\n")
                injected = True
    if not injected:
        raise RuntimeError(f"go2.xml: no '{BASE_LINK}' to attach the "
                           "tracking camera to (upstream model changed?)")
    return "".join(lines)


def prepare_runtime():
    """(Re)create the runtime directory; returns the simulator binary in it."""
    sim_bin = build_simulator()
    shutil.rmtree(RUNTIME, ignore_errors=True)
    model = os.path.join(RUNTIME, "model")
    os.makedirs(os.path.join(RUNTIME, "bin"))
    os.makedirs(os.path.join(RUNTIME, "lib"))
    os.makedirs(model)

    exe = os.path.join(RUNTIME, "bin", "unitree_mujoco")
    shutil.copy2(sim_bin, exe)
    for lib in DDS_LIBS:
        os.symlink(os.path.join(SDK_LIB, lib),
                   os.path.join(RUNTIME, "lib", lib))
    for name in ("go2.xml", "assets"):
        os.symlink(os.path.join(GO2_MODEL, name), os.path.join(model, name))
    for scene in sorted(os.listdir(SCENES)):
        shutil.copy2(os.path.join(SCENES, scene), model)
    with open(os.path.join(model, "go2_track.xml"), "w") as f:
        f.write(_go2_track_xml())

    # The simulator reads <exe dir>/../config.yaml; start from the upstream
    # file (all keys it requires) and set what the loopback needs.
    with open(os.path.join(SUBMODULE, "simulate", "config.yaml")) as f:
        config = yaml.safe_load(f)
    config.update(robot="go2", robot_scene=os.path.join(model, SCENE),
                  domain_id=DOMAIN_ID, interface=INTERFACE,
                  print_scene_information=0)
    with open(os.path.join(RUNTIME, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return exe


class VirtualDisplay:
    """An Xvfb server on a free display number (the simulator's GLFW window
    needs a display; there is no headless mode)."""

    def __init__(self, size="1280x1024x24"):
        self.size = size
        self.proc = None
        self.name = None

    def start(self):
        read_fd, write_fd = os.pipe()
        self.proc = subprocess.Popen(
            ["Xvfb", "-displayfd", str(write_fd), "-screen", "0", self.size,
             "-nolisten", "tcp"], pass_fds=(write_fd,),
            stderr=subprocess.DEVNULL)  # xkbcomp keysym warnings
        os.close(write_fd)
        with os.fdopen(read_fd) as f:
            number = f.readline().strip()  # written once the server is up
        if not number:
            raise RuntimeError("Xvfb failed to start")
        self.name = ":" + number

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=10)
            self.proc = None
