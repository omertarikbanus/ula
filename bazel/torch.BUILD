# BUILD file for the @torch overlay: the LibTorch that ships inside the dev
# image's torch wheel (see MODULE.bazel). Only the C++ API pieces the policy
# backend needs: headers and libtorch / libtorch_cpu / libc10.

load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_import(
    name = "c10",
    shared_library = "lib/libc10.so",
)

cc_import(
    name = "torch_cpu",
    shared_library = "lib/libtorch_cpu.so",
    deps = [":c10"],
)

cc_import(
    name = "torch_lib",
    shared_library = "lib/libtorch.so",
    deps = [":torch_cpu"],
)

cc_library(
    name = "torch",
    hdrs = glob(["include/**"]),
    includes = [
        "include",
        "include/torch/csrc/api/include",
    ],
    # The binaries are installed outside Bazel's output tree (make go2), so
    # the wheel's lib directory goes into the runpath as an absolute path.
    linkopts = ["-Wl,-rpath,/opt/venv/lib/python3.12/site-packages/torch/lib"],
    deps = [":torch_lib"],
)
