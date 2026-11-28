# BUILD file for the @unitree_sdk2 overlay of third-party/unitree_sdk2 (see
# MODULE.bazel). Mirrors the SDK's CMakeLists.txt: a prebuilt static
# libunitree_sdk2.a plus the bundled CycloneDDS shared libraries (ddsc, ddscxx),
# per architecture. The SDK's examples are not built.

load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

# The shared libraries carry SONAMEs libddsc.so.0 / libddscxx.so.0 (the .so.0
# files in the checkout are symlinks to the .so files). Importing the .so.0
# names makes the _solib symlink match the DT_NEEDED entries of the binaries,
# so they resolve through the binary's runpath.
cc_import(
    name = "ddsc",
    shared_library = select({
        "@platforms//cpu:aarch64": "thirdparty/lib/aarch64/libddsc.so.0",
        "@platforms//cpu:x86_64": "thirdparty/lib/x86_64/libddsc.so.0",
    }),
)

cc_import(
    name = "ddscxx",
    shared_library = select({
        "@platforms//cpu:aarch64": "thirdparty/lib/aarch64/libddscxx.so.0",
        "@platforms//cpu:x86_64": "thirdparty/lib/x86_64/libddscxx.so.0",
    }),
    deps = [":ddsc"],
)

cc_import(
    name = "sdk_archive",
    static_library = select({
        "@platforms//cpu:aarch64": "lib/aarch64/libunitree_sdk2.a",
        "@platforms//cpu:x86_64": "lib/x86_64/libunitree_sdk2.a",
    }),
)

cc_library(
    name = "unitree_sdk2",
    hdrs = glob([
        "include/**/*",
        "thirdparty/include/**/*",
    ]),
    includes = [
        "include",
        "thirdparty/include",
        "thirdparty/include/ddscxx",
    ],
    linkopts = ["-lpthread"],
    deps = [
        ":ddsc",
        ":ddscxx",
        ":sdk_archive",
    ],
)
