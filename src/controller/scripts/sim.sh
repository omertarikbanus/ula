#!/bin/bash

export CFG=$PWD/../config
export CONFIG_DIR=$CFG/default
export VERSION_DIR=$CFG/versions/sim
export ROBOT_DIR=$CFG/robots/sim
# Log output goes to ../data/current (gitignored, absent in a fresh clone).
mkdir -p ../data/current
./simulation "$@"
