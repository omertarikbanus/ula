/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * What the whole-body controller tracks: trunk pose and velocity, and each
 * foot's motion and force.
 */

#ifndef ULA_CONTROL_CORE_BODY_TARGETS_HH
#define ULA_CONTROL_CORE_BODY_TARGETS_HH

#include <cmath>

#include "control/LocomotionCtrlData.hh"
#include "control/core/common.hh"
#include "control/core/messages.hh"

namespace ula::core {

using quadruped::FootForceTargets;
using quadruped::FootstepTargets;
using quadruped::GaitSchedule;
using quadruped::RlDesiredVelocity;
using quadruped::StateEstimate;

// Reset by setting initialized to false: the next tick sets the rest.
struct BodyTargetState {
  bool initialized = false;
  Vec2<float> v_body;    // commanded velocity, rate limited
  Vec2<float> position;  // desired world position
};

// One control tick. body_height is the nominal stance height (m), dt the
// control period (s).
ULA_HD inline LocomotionCtrlData<float> bodyTargets(
    BodyTargetState& state, const StateEstimate<float>& estimate,
    const GaitSchedule& gait, const FootstepTargets& footsteps,
    const RlDesiredVelocity& desired, const FootForceTargets& forces,
    float body_height, float dt) {
  if (!state.initialized) {
    state.v_body.setZero();
    state.position[0] = estimate.position[0];
    state.position[1] = estimate.position[1];
    state.initialized = true;
  }

  constexpr float kMaxStepChange = 0.2f;
  for (int axis = 0; axis < 2; ++axis) {
    const float delta = clampTo(desired.body_velocity[axis] - state.v_body[axis],
                                -kMaxStepChange, kMaxStepChange);
    state.v_body[axis] += delta;
  }

  // Keep WBIC body-position and body-velocity commands consistent by
  // integrating in world frame, same approach as Convex MPC.
  const Vec3<float> v_body(state.v_body[0], state.v_body[1], 0.0f);
  const Vec3<float> v_des_world = estimate.rBody.transpose() * v_body;
  constexpr float kMaxPosError = 0.1f;
  for (int axis = 0; axis < 2; ++axis) {
    state.position[axis] += dt * v_des_world[axis];
    state.position[axis] =
        clampTo(state.position[axis], estimate.position[axis] - kMaxPosError,
                estimate.position[axis] + kMaxPosError);
  }

  LocomotionCtrlData<float> cmd;
  cmd.setZero();
  cmd.pBody_des[0] = state.position[0];
  cmd.pBody_des[1] = state.position[1];
  cmd.vBody_des = v_des_world;
  // Along the ground; the slope is zero unless the planner follows it.
  const Vec2<float>& slope = footsteps.ground_slope;
  cmd.vBody_des[2] = slope.dot(cmd.vBody_des.head<2>());

  cmd.vBody_Ori_des[2] = desired.body_velocity[2];
  cmd.pBody_RPY_des[2] = estimate.rpy[2] + cmd.vBody_Ori_des[2] * dt;
  // Trunk parallel to the ground: the slope along the heading sets the pitch
  // (nose up is negative), the slope to the left the roll.
  const float cos_yaw = std::cos(estimate.rpy[2]);
  const float sin_yaw = std::sin(estimate.rpy[2]);
  const float slope_ahead = cos_yaw * slope[0] + sin_yaw * slope[1];
  const float slope_left = -sin_yaw * slope[0] + cos_yaw * slope[1];
  cmd.pBody_RPY_des[0] = std::atan(slope_left);
  cmd.pBody_RPY_des[1] = -std::atan(slope_ahead);

  for (int leg = 0; leg < kLegs; ++leg) {
    cmd.pFoot_des[leg] = footsteps.pFoot_des[leg];
    cmd.vFoot_des[leg] = footsteps.vFoot_des[leg];
    cmd.aFoot_des[leg] = footsteps.aFoot_des[leg];

    const bool leg_in_contact = gait.contact_state[leg] > 0.0f;
    cmd.contact_state[leg] = leg_in_contact ? 1.0f : 0.0f;
    if (leg_in_contact) {
      cmd.Fr_des[leg] = forces.forces[leg];
    }
  }

  // The convex-MPC baseline reads the same nominal height. The policy adds its
  // own residual (action 23, bounded to +-height_residual_limit).
  cmd.pBody_des[2] =
      footsteps.ground_height + body_height + desired.height_residual;
  return cmd;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_BODY_TARGETS_HH
