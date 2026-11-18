#!/bin/bash
# Go2 hardware process (real robot, DDS domain 0 on the robot-facing NIC).
export CFG=$PWD/../config
export CONFIG_DIR=$CFG/default
export VERSION_DIR=$CFG/versions/go2
export ROBOT_DIR=$CFG/robots/unitree_go2
./go2robot "$@"
