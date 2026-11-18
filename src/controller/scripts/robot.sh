#!/bin/bash

export CFG=$PWD/../config
export CONFIG_DIR=$CFG/default
export VERSION_DIR=$CFG/versions/robotv1
export ROBOT_DIR=$CFG/robots/robotv1r1
# Log output goes to ../data/current (gitignored, absent in a fresh clone).
mkdir -p ../data/current
./robot "$@"
