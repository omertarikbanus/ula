/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * The policy's action in [-1, 1] as physical targets.
 *
 * [0..2]   residual on the base velocity [vx, vy, yaw_rate]
 * [3..14]  foot force targets, [fx, fy, fz] per leg
 * [15..22] foothold offsets, [dx, dy] per leg, body axes
 * [23]     body height residual
 * [24]     gait phase delta
 * [25]     swing height, optional
 * or, also optional, the swing curve of each leg:
 * [25..28] swing height
 * [29..32] the part of the swing in which the foot only rises
 */

#ifndef ULA_CONTROL_CORE_ACTION_HH
#define ULA_CONTROL_CORE_ACTION_HH

#include <cmath>

#include "control/core/common.hh"
#include "control/core/gait.hh"
#include "control/core/messages.hh"

namespace ula::core {

using quadruped::FootForceTargets;
using quadruped::FootstepResiduals;
using quadruped::RlDesiredVelocity;

constexpr int kActionDim = 25;
constexpr int kSwingHeightIndex = kActionDim;
constexpr int kSwingCurveDim = kActionDim + 2 * kLegs;

struct ActionConfig {
  float linear_limit, yaw_limit, force_xy_limit, force_z_max, residual_xy_scale,
      height_limit, phase_delta_min, phase_delta_max;
  // The command is bounded by a base cap plus the residual's limit. The base
  // cap is range_cap (the largest |vx|, |vy|, |yaw| of the random command
  // ranges) with use_range_cap, else the magnitude of the base command.
  bool use_range_cap;
  Vec3<float> range_cap;
};

struct ActionCommand {
  RlDesiredVelocity desired;
  FootForceTargets forces;
  FootstepResiduals residuals;
  float phase_delta;
};

ULA_HD inline float mapRange(float x, float in_min, float in_max, float out_min,
                             float out_max) {
  if (in_max == in_min) {
    return out_min;
  }
  return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min;
}

// With fewer than kActionDim numbers there is no action yet: the base command
// alone. Numbers that are missing or not finite read as 0. action may be null
// when count is 0.
ULA_HD inline ActionCommand decodeAction(const ActionConfig& config,
                                         const float* action, int count,
                                         const Vec3<float>& base_velocity) {
  ActionCommand command;
  command.forces.reset();
  command.residuals.reset();
  command.phase_delta = kDefaultPhaseDelta;
  RlDesiredVelocity& desired = command.desired;

  if (count >= kActionDim) {
    auto read = [&](int index) -> float {
      if (index >= count) {
        return 0.0f;
      }
      const float value = action[index];
      return std::isfinite(value) ? value : 0.0f;
    };

    const float linear = config.linear_limit, yaw = config.yaw_limit;
    desired.body_velocity[0] =
        base_velocity[0] + mapRange(read(0), -1.0f, 1.0f, -linear, linear);
    desired.body_velocity[1] =
        base_velocity[1] + mapRange(read(1), -1.0f, 1.0f, -linear, linear);
    desired.body_velocity[2] =
        base_velocity[2] + mapRange(read(2), -1.0f, 1.0f, -yaw, yaw);

    const float force_xy = config.force_xy_limit;
    for (int leg = 0; leg < kLegs; ++leg) {
      const int force_base = 3 + leg * 3;
      const int residual_base = 15 + leg * 2;
      Vec3<float>& force = command.forces.forces[leg];
      force[0] = mapRange(read(force_base + 0), -1.0f, 1.0f, -force_xy, force_xy);
      force[1] = mapRange(read(force_base + 1), -1.0f, 1.0f, -force_xy, force_xy);
      force[2] = mapRange(read(force_base + 2), -1.0f, 1.0f, 0.0f,
                          config.force_z_max);
      Vec3<float>& offset = command.residuals.offsets[leg];
      offset[0] = read(residual_base + 0) * config.residual_xy_scale;
      offset[1] = read(residual_base + 1) * config.residual_xy_scale;
      offset[2] = 0.0f;
    }

    const bool curves = count >= kSwingCurveDim;
    for (int leg = 0; leg < kLegs && count > kSwingHeightIndex; ++leg) {
      command.residuals.swing_height[leg] = mapRange(
          read(kSwingHeightIndex + (curves ? leg : 0)), -1.0f, 1.0f, 0.05f, 0.25f);
      if (curves) {
        command.residuals.lift_first[leg] =
            0.5f * clampTo(read(kSwingHeightIndex + kLegs + leg), -1.0f, 1.0f);
      }
    }

    // Body-height residual: the only action that reaches pBody_des[2].
    desired.height_residual = mapRange(read(23), -1.0f, 1.0f,
                                       -config.height_limit,
                                       config.height_limit);

    command.phase_delta =
        mapRange(read(kActionDim - 1), -1.0f, 1.0f, config.phase_delta_min,
                 config.phase_delta_max);
  } else {
    desired.body_velocity = base_velocity;
  }

  for (int axis = 0; axis < 3; ++axis) {
    float base_cap = config.use_range_cap ? config.range_cap[axis]
                                          : std::fabs(base_velocity[axis]);
    if (!std::isfinite(base_cap)) base_cap = 0.0f;
    float limit = axis < 2 ? config.linear_limit : config.yaw_limit;
    if (!std::isfinite(limit) || limit < 0.0f) limit = 0.0f;
    const float cap = base_cap + limit;
    desired.body_velocity[axis] =
        clampTo(desired.body_velocity[axis], -cap, cap);
  }
  return command;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_ACTION_HH
