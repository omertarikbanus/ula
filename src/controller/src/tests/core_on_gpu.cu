/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * Compile check for `make cuda-check`: calls every function in
 * include/control/core from GPU kernels. It is never run.
 */

#include "control/LocomotionCtrlData.hh"
#include "control/core/common.hh"
#include "control/core/leg.hh"
#include "control/core/messages.hh"

using namespace ula::core;

__global__ void checkCommon(float* out) {
  LegControllerCommand<float> command;
  LocomotionCtrlData<float> data;
  data.setZero();
  quadruped::StateEstimate<float> state;
  quadruped::GaitSchedule gait;
  quadruped::FootstepTargets footsteps;
  footsteps.reset();
  const Mat3<float> r = rotationFromQuat<float>(state.orientation) *
                        rotationFromRpy<float>(state.rpy) *
                        crossMatrix<float>(state.position);
  out[0] = clampTo(r(0, 0), 0.f, 1.f) + gait.contact_state[0] +
           footsteps.bump + data.contact_state[0] + command.qDes[0];
}
