#!/bin/bash
# Go2 low-level bench tool against the unitree_mujoco loopback simulator
# (DDS domain 1 on lo). Testing pipeline Stages 2-3.
export CFG=$PWD/../config
export CONFIG_DIR=$CFG/default
export VERSION_DIR=$CFG/versions/go2
export ROBOT_DIR=$CFG/robots/unitree_go2_loopback
./go2bench "$@"
