# EnvPool's third_party/tinyxml2/tinyxml2.BUILD plus `includes`: the controller
# includes <tinyxml2.h>, which must resolve to this archive (the one MuJoCo
# links) and not to a system copy of a different version.

load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "tinyxml2",
    srcs = ["tinyxml2.cpp"],
    hdrs = ["tinyxml2.h"],
    includes = ["."],
)
