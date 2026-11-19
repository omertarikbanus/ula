# BUILD file for the @unitree_mujoco overlay of third-party/unitree_mujoco (see
# MODULE.bazel): the MuJoCo-based Unitree simulator with its unitree_sdk2 DDS
# bridge. Mirrors simulate/CMakeLists.txt; the joystick test tool is not built,
# and the CMake file's dead `fmt` link entry is dropped.

load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library")

package(default_visibility = ["//visibility:public"])

# The SDK's dds_wrapper headers include <eigen3/Eigen/Dense> (the Debian
# layout); Bazel's Eigen exposes <Eigen/Dense>. Forward the one header.
genrule(
    name = "eigen3_dense",
    outs = ["eigen3_include/eigen3/Eigen/Dense"],
    cmd = "echo '#include <Eigen/Dense>' > $@",
)

cc_library(
    name = "eigen3_layout",
    hdrs = [":eigen3_dense"],
    includes = ["eigen3_include"],
    deps = ["@eigen"],
)

cc_binary(
    name = "unitree_mujoco",
    srcs = [
        "simulate/src/joystick/joystick.cc",
        "simulate/src/joystick/joystick.h",
        "simulate/src/main.cc",
        "simulate/src/param.h",
        "simulate/src/physics_joystick.h",
        "simulate/src/unitree_sdk2_bridge.h",
    ],
    # Third-party sources: no warnings (the SDK headers produce pages of them).
    copts = ["-w"],
    cxxopts = ["-std=c++20"],
    includes = ["simulate/src"],
    # The harness runs a copy of the binary from <runtime>/bin and provides the
    # DDS libraries in <runtime>/lib (evaluation/hardware/sim_runtime.py).
    linkopts = ["-Wl,-rpath,$$ORIGIN/../lib"],
    deps = [
        ":eigen3_layout",
        "@boost.program_options",
        "@mujoco//:mujoco_obj_decoder_plugin_lib",  # mesh decoders (go2 assets)
        "@mujoco//:mujoco_stl_decoder_plugin_lib",
        "@mujoco_simulate//:simulate",
        "@unitree_sdk2",
        "@yaml-cpp",
    ],
)
