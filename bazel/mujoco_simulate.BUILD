# BUILD file for the @mujoco_simulate archive: the MuJoCo 3.11.0 `simulate` UI
# (Simulate class and its GLFW platform adapter), compiled against the one
# MuJoCo of the build (@mujoco). EnvPool's mujoco.BUILD does not include it.
# GLFW comes from the dev image.

load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "simulate",
    srcs = [
        "simulate/glfw_adapter.cc",
        "simulate/glfw_dispatch.cc",
        "simulate/platform_ui_adapter.cc",
        "simulate/simulate.cc",
    ],
    hdrs = [
        "simulate/array_safety.h",
        "simulate/glfw_adapter.h",
        "simulate/glfw_dispatch.h",
        "simulate/platform_ui_adapter.h",
        "simulate/simulate.h",
    ],
    cxxopts = ["-std=c++20"],
    includes = ["simulate"],
    linkopts = [
        "-lglfw",
        "-lGL",
        "-lpthread",
    ],
    deps = [
        "@lodepng",
        "@mujoco//:mujoco_lib",
    ],
)
