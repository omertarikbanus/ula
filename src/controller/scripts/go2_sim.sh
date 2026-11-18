#!/bin/bash
# Go2 hardware process against the unitree_mujoco loopback simulator
# (DDS domain 1 on lo). Same binary and code path as the real robot; only
# the DDS endpoint differs.
export CFG=$PWD/../config
export CONFIG_DIR=$CFG/default
export VERSION_DIR=$CFG/versions/go2
export ROBOT_DIR=$CFG/robots/unitree_go2_loopback
./go2robot "$@"
