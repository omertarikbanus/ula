#!/usr/bin/env bash
# Bootstrap for the Go2 loopback testing pipeline (Stage B of
# docs/GO2_TESTING_PIPELINE.md). The unitree_mujoco simulator is VENDORED
# at third-party/unitree_mujoco (upstream: github.com/unitreerobotics/
# unitree_mujoco, go2 model only; the dead "fmt" link entry is already
# removed in the vendored simulate/CMakeLists.txt). Build outputs land in
# the vendored tree's simulate/build and in $PREFIX; nothing outside
# quadcontrol/ is modified.
#
# Environment:
#   QUADCONTROL_ROOT    this repo            (default: two levels up)
#   PREFIX              scratch install root (default /tmp/opencode/prefix)
#   MUJOCO_SRC          MuJoCo source tree   (default ~/mujoco; headers +
#                                              the simulate UI sources)
#   MUJOCO_LIB          MuJoCo install lib   (default /usr/local/lib)
#
# This machine's notes (as-built): yaml-cpp and the unitree_sdk2 are built
# into $PREFIX (not installable system-wide here); MuJoCo is a system
# dependency (source at ~/mujoco, libraries in /usr/local/lib), exposed to
# the simulator through the mujoco-shim layout its CMakeLists expects.

set -euo pipefail

PREFIX=${PREFIX:-/tmp/opencode/prefix}
QUADCONTROL_ROOT=${QUADCONTROL_ROOT:-"$(cd "$(dirname "$0")/../.." && pwd)"}
UNITREE_MUJOCO_DIR="$QUADCONTROL_ROOT/third-party/unitree_mujoco"
MUJOCO_SRC=${MUJOCO_SRC:-"$HOME/mujoco"}
MUJOCO_LIB=${MUJOCO_LIB:-/usr/local/lib}
YAML_SRC=/tmp/opencode/deps/yaml-cpp
YAML_BUILD="$YAML_SRC/build"
SDK_BUILD=/tmp/opencode/sdk2-build
SIM_BUILD="$UNITREE_MUJOCO_DIR/simulate/build"
SCENES="$(cd "$(dirname "$0")" && pwd)/scenes"

echo "== bootstrap: unitree_mujoco loopback (prefix $PREFIX) =="

mkdir -p "$PREFIX"

# 1. Simulator dependencies that are not installed system-wide here.
if [ ! -f "$PREFIX/lib/libyaml-cpp.so" ]; then
  echo "== building yaml-cpp =="
  [ -d "$YAML_SRC" ] || \
    git clone --depth 1 https://github.com/jbeder/yaml-cpp "$YAML_SRC"
  cmake -S "$YAML_SRC" -B "$YAML_BUILD" \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" -DYAML_BUILD_SHARED_LIBS=ON \
        -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF \
        -DYAML_CPP_BUILD_CONTRIB=OFF > /dev/null
  cmake --build "$YAML_BUILD" --target install --parallel 8
fi

# 2. Install the vendored SDK where the simulator's find_package sees it
#    (its CMakeLists hard-codes /opt/unitree_robotics; a prefix on
#    CMAKE_PREFIX_PATH is searched first).
if [ ! -f "$PREFIX/lib/libunitree_sdk2.a" ]; then
  echo "== installing the vendored unitree_sdk2 =="
  cmake -S "$QUADCONTROL_ROOT/third-party/unitree_sdk2" -B "$SDK_BUILD" \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" -DBUILD_EXAMPLES=OFF > /dev/null
  cmake --build "$SDK_BUILD" --target install --parallel 8
fi

# 3. MuJoCo shim: the simulator expects ./mujoco/{include,simulate,lib}.
#    MuJoCo itself is a system dependency (see the header note); fail
#    clearly when it is not where the environment says it is.
if [ ! -e "$UNITREE_MUJOCO_DIR/simulate/mujoco" ]; then
  echo "== creating the mujoco shim =="
  if [ ! -d "$MUJOCO_SRC/include" ] || [ ! -d "$MUJOCO_LIB" ]; then
    echo "MuJoCo not found (MUJOCO_SRC=$MUJOCO_SRC, MUJOCO_LIB=$MUJOCO_LIB)." >&2
    echo "Install MuJoCo or point the variables at it; it cannot be vendored." >&2
    exit 1
  fi
  mkdir -p /tmp/opencode/mujoco-shim
  ln -sfn "$MUJOCO_SRC/include" /tmp/opencode/mujoco-shim/include
  ln -sfn "$MUJOCO_SRC/simulate" /tmp/opencode/mujoco-shim/simulate
  ln -sfn "$MUJOCO_LIB" /tmp/opencode/mujoco-shim/lib
  ln -sfn /tmp/opencode/mujoco-shim "$UNITREE_MUJOCO_DIR/simulate/mujoco"
fi

# 4. Build the simulator (jstest does not compile against current SDK
#    headers and is not needed). Configure once, but always run the build:
#    it is a cheap no-op when fresh and picks up vendored source edits.
if [ ! -f "$SIM_BUILD/CMakeCache.txt" ]; then
  echo "== configuring unitree_mujoco =="
  cmake -S "$UNITREE_MUJOCO_DIR/simulate" -B "$SIM_BUILD" \
        -DCMAKE_PREFIX_PATH="$PREFIX" \
        -DCMAKE_EXE_LINKER_FLAGS="-L$PREFIX/lib" > /dev/null
fi
echo "== building unitree_mujoco =="
cmake --build "$SIM_BUILD" --target unitree_mujoco --parallel 8

# Harness scenes (versioned in evaluation/hardware/scenes): scene_hwtest =
# flat floor, 1 ms physics, floor friction 1.0; scene_track = the same plus a
# trackcom camera on base_link (go2_track.xml) as the initial viewer camera.
GO2_MODEL_DIR="$UNITREE_MUJOCO_DIR/unitree_robots/go2"
cp "$SCENES/scene_hwtest.xml" "$SCENES/scene_track.xml" "$GO2_MODEL_DIR/"
sed '/<body name="base_link"/a\      <camera name="track" mode="trackcom" pos="-1.2 -1.6 0.6" xyaxes="0.8 -0.6 0 0.172 0.230 0.957" fovy="50"/>' \
  "$GO2_MODEL_DIR/go2.xml" > "$GO2_MODEL_DIR/go2_track.xml"
# The camera is what keeps the robot in frame for screenshots: verify the
# anchor matched, a silently camera-less go2_track.xml would pass unnoticed.
grep -q 'camera name="track"' "$GO2_MODEL_DIR/go2_track.xml" || {
  echo "go2_track.xml: tracking camera not injected (base_link anchor moved?)" >&2
  exit 1
}

echo "== bootstrap done =="
echo "simulator: $SIM_BUILD/unitree_mujoco"
echo "run stages with: evaluation/hardware/run_loopback.py --stage all"
