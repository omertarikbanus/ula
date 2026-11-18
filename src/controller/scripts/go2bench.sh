#!/bin/bash
# Go2 low-level bench tool (real robot, DDS domain 0). See go2bench --help.
export CFG=$PWD/../config
export CONFIG_DIR=$CFG/default
export VERSION_DIR=$CFG/versions/go2
export ROBOT_DIR=$CFG/robots/unitree_go2
./go2bench "$@"
