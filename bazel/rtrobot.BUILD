# BUILD file for the @rtrobot overlay of third-party/rtrobot (see MODULE.bazel).
# Mirrors rtrobot's CMake libraries; the log tools and tests are not built.

load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "rtcore",
    srcs = [
        "src/rtcore/ConfigInput.cc",
        "src/rtcore/ConfigTable.cc",
        "src/rtcore/LogJob.cc",
        "src/rtcore/LogServer.cc",
        "src/rtcore/Module.cc",
        "src/rtcore/ModuleManager.cc",
        "src/rtcore/Profiler.cc",
        "src/rtcore/ThreadUtil.cc",
        "src/rtcore/ThreadedLoop.cc",
        "src/rtcore/toml.c",
    ],
    hdrs = glob(["include/rtcore/*"]),
    includes = ["include"],
    linkopts = ["-lpthread"],
)

cc_library(
    name = "rtclient",
    srcs = [
        "src/rtclient/LogClient.cc",
        "src/rtclient/WriteASCII.cc",
        "src/rtclient/WriteCSV.cc",
        "src/rtclient/WriteML.cc",
        "src/rtclient/WriteRaw.cc",
    ],
    hdrs = glob(["include/rtclient/*"]),
    includes = ["include"],
    deps = [":rtcore"],
)
