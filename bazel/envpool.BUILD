# Root BUILD file for the @envpool overlay of third-party/envpool (see
# MODULE.bazel). It replaces upstream's root BUILD, which only packages the
# wheel and pulls in EnvPool's pip hubs. The overlay keeps the platform
# config_settings that EnvPool's own BUILD files (envpool/core, third_party/*)
# reference as @envpool//:<name>; everything below the root is upstream as is.

package(default_visibility = ["//visibility:public"])

config_setting(
    name = "linux",
    constraint_values = ["@platforms//os:linux"],
)

config_setting(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
)

config_setting(
    name = "linux_arm64",
    constraint_values = [
        "@platforms//cpu:arm64",
        "@platforms//os:linux",
    ],
)

config_setting(
    name = "windows",
    constraint_values = ["@platforms//os:windows"],
)
