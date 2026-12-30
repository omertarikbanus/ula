/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * Compile check for `make cuda-check`: calls every function in
 * include/control/core from GPU kernels. It is never run.
 */

#include "control/LocomotionCtrlData.hh"
#include "control/core/action.hh"
#include "control/core/base_state.hh"
#include "control/core/body_targets.hh"
#include "control/core/footsteps.hh"
#include "control/core/gait.hh"
#include "control/core/swing.hh"
#include "control/core/common.hh"
#include "control/core/dynamics.hh"
#include "control/core/force_observer.hh"
#include "control/core/leg.hh"
#include "control/core/messages.hh"
#include "control/core/whole_body.hh"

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

__global__ void checkLegAndState(float* out) {
  LegGeometry<float> geometry{};
  const Vec3<float> zero = Vec3<float>::Zero();
  const Vec3<float> down(0.f, 0.f, -1.f);
  Vec3<float> p, feet[4] = {zero, zero, zero, zero};
  Mat3<float> J;
  legKinematics<float>(geometry, 0, zero, down, p, J);
  LegControllerCommand<float> command;
  const JointCommand<float> joint =
      jointCommand<float>(command, zero, zero, p, zero, J, zero);

  quadruped::StateEstimate<float> estimate;
  const Quat<float> identity(1.f, 0.f, 0.f, 0.f);
  setOrientation<float>(estimate, identity, zero, zero);
  BaseFilterState<float> filter;
  resetBaseFilter<float>(filter, zero, zero, estimate.rBody, feet);
  const BaseFilterConfig<float> config{.002f, .02f, .02f, .002f,
                                       .001f, .1f,  .001f};
  const Vec4<float> phase = Vec4<float>::Zero();
  stepBaseFilter<float>(config, filter, estimate, feet, feet, phase, &phase);
  const float noise[12] = {};
  setTruth<float>(estimate, zero, identity, zero, zero, noise);
  out[0] = joint.tau_ff[0] + estimate.position[0];
}

__global__ void checkTargets(float* out) {
  const ActionConfig action_config{};
  const Vec3<float> zero = Vec3<float>::Zero();
  const float action[26] = {};
  const ActionCommand command =
      decodeAction(action_config, action, 26, zero);

  const GaitConfig gait_config{{0.f, .5f, .5f, 0.f}, {.5f, .5f, .5f, .5f}};
  GaitState gait_state;
  resetGait(gait_state, .002f);
  const quadruped::GaitSchedule gait =
      stepGait(gait_config, gait_state, command.phase_delta, .002f);

  const FootstepConfig footstep_config{LegGeometry<float>{}, true, true};
  FootstepState footstep_state;
  resetFootsteps(footstep_state);
  quadruped::StateEstimate<float> estimate;
  const Vec3<float> feet[4] = {zero, zero, zero, zero};
  const float force[12] = {};
  const quadruped::FootstepTargets footsteps = planFootsteps(
      footstep_config, footstep_state, estimate, feet, gait, command.desired,
      command.residuals, force, .002f);

  BodyTargetState body_state;
  const LocomotionCtrlData<float> data =
      bodyTargets(body_state, estimate, gait, footsteps, command.desired,
                  command.forces, .32f, .002f);
  out[0] = data.pBody_des[2];
}

__global__ void checkWholeBody(const RobotModel<float>* model,
                               const RobotState<float>* state,
                               const WholeBodyConfig<float>* config,
                               LocomotionCtrlData<float>* data,
                               ForceObserverState<float>* observer,
                               Vec4<float>* previous_contact, float* out) {
  Dynamics<float> dynamics;
  WholeBodyOutput<float> result;
  bool ok = computeDynamics<float>(*model, *state, dynamics);
  alignSwingStart<float>(*previous_contact, dynamics.foot_position, *data);
  ok = solveWholeBody<float, float>(*config, *state, dynamics, *data, result) &&
       ok;
  ok = solveWholeBody<float>(*config, *state, dynamics, *data, result) && ok;
  applyKneeFloor<float>(config->knee_lower_limit, state->q, result);
  updateForceObserver<float>(*observer, *state, dynamics, result.tau_ff, 500.f,
                             .002f);
  const Vec3<float> force =
      legForce<float>(dynamics, observer->tau_d, 0, 500.f);
  Vec3<float> joints[12];
  jointPositions<float>(*model, *state, joints);
  out[0] = ok ? result.tau_ff[0] + force[0] + joints[0][0] : 0.f;
}
