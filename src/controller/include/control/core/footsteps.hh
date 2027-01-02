/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * Where the feet go: stance feet stay, swing feet follow a curve to the next
 * foothold. Optionally fits the ground's slope and steps high after a bump.
 * The foothold heuristic follows ConvexMPCLocomotion of MIT Cheetah-Software.
 */

#ifndef ULA_CONTROL_CORE_FOOTSTEPS_HH
#define ULA_CONTROL_CORE_FOOTSTEPS_HH

#include <cmath>

#include "control/core/common.hh"
#include "control/core/leg.hh"
#include "control/core/messages.hh"
#include "control/core/swing.hh"

namespace ula::core {

using quadruped::FootstepResiduals;
using quadruped::FootstepTargets;
using quadruped::GaitSchedule;
using quadruped::RlDesiredVelocity;
using quadruped::StateEstimate;

struct FootstepConfig {
  LegGeometry<float> legs;
  bool follow_ground, bump_reflex;
  float swing_pause;    // see swingPoint()
};

struct FootstepState {
  float previous_contact[4];
  Vec3<float> swing_start[4];  // world frame, where the foot lifted off
  // Slope of the ground (see FootstepTargets), kept between control ticks, and
  // the centre of the current stance feet, a point on that ground.
  Vec2<float> ground_slope;
  Vec3<float> stance_center;
  // Bump reflex: the share of its time left (see FootstepTargets) and the
  // trunk's pitch, smoothed.
  float bump, pitch;
};

ULA_HD inline void resetFootsteps(FootstepState& state) {
  for (int leg = 0; leg < kLegs; ++leg) {
    state.previous_contact[leg] = 1.0f;
    state.swing_start[leg].setZero();
  }
  state.ground_slope.setZero();
  state.stance_center.setZero();
  state.bump = 0.0f;
  state.pitch = 0.0f;
}

// Farthest the foot can be from the abad joint: the thigh-to-foot distance is
// largest at the knee's straightest limit, and the leg plane sits
// abad + knee-y offset from the abad axis.
ULA_HD inline float legReach(const LegGeometry<float>& legs) {
  const float l2 = legs.thigh;
  const float l3 = legs.calf;
  const float d = legs.abad + legs.knee_y;
  return std::sqrt(l2 * l2 + l3 * l3 +
                   2.0f * l2 * l3 * std::cos(legs.knee_lower_limit) + d * d);
}

// Fits the ground's slope to the feet in stance, from the joint angles and the
// trunk's attitude alone. A trot has two feet down at a time, which show the
// slope along one diagonal only, so the estimate moves a little towards the
// current feet at every tick and the two diagonals complete it. With fewer
// than two feet down the estimate stays as it is.
ULA_HD inline void updateGround(FootstepState& state, const GaitSchedule& gait,
                                const Vec3<float> foot_world[4], float dt) {
  Vec3<float> center = Vec3<float>::Zero();
  int stance = 0;
  for (int leg = 0; leg < kLegs; ++leg) {
    if (gait.contact_state[leg] > 0.0f) {
      center += foot_world[leg];
      ++stance;
    }
  }
  if (stance < 2) return;
  center /= static_cast<float>(stance);
  state.stance_center = center;

  Vec2<float> step = Vec2<float>::Zero();
  float spread = 0.0f;
  for (int leg = 0; leg < kLegs; ++leg) {
    if (gait.contact_state[leg] <= 0.0f) continue;
    const Vec3<float> d = foot_world[leg] - center;
    step += (d[2] - state.ground_slope.dot(d.head<2>())) * d.head<2>();
    spread += d.head<2>().squaredNorm();
  }
  if (spread < 1e-4f) return;
  // Long enough to smooth out single steps: on 10 cm stairs 0.2 s made the
  // trunk rock and the robot fall far more often than 0.8 s.
  constexpr float kFilterTime = 0.8f;
  state.ground_slope += dt / kFilterTime / spread * step;
  constexpr float kMaxSlope = 0.7f;  // 35 degrees
  const float slope = state.ground_slope.norm();
  if (slope > kMaxSlope) state.ground_slope *= kMaxSlope / slope;
}

// The bump reflex. A front foot that is pushed back in mid-swing has hit
// something, such as a stair, so for the next two seconds all feet step high.
// Not while the trunk points down: high steps make the robot tip over there.
ULA_HD inline void updateBump(FootstepState& state, const GaitSchedule& gait,
                              const Vec3<float>& rpy,
                              const float foot_force[12], float dt) {
  constexpr float kReflexTime = 2.0f;       // s
  constexpr float kBumpForce = 60.0f;       // N
  constexpr float kMinSwingTime = 0.04f;    // s, to be clear of the lift-off
  constexpr float kPitchFilterTime = 0.2f;  // s
  constexpr float kPitchDown = 0.105f;      // rad, 6 degrees
  state.pitch += dt / kPitchFilterTime * (rpy[1] - state.pitch);
  if (state.pitch > kPitchDown) {
    state.bump = 0.0f;
    return;
  }
  const float left = state.bump - dt / kReflexTime;
  state.bump = left < 0.0f ? 0.0f : left;
  for (int leg = 0; leg < 2; ++leg) {  // the front legs
    const float swing_time = gait.swing_phase[leg] * gait.swing_duration[leg];
    if (gait.contact_state[leg] > 0.0f || swing_time < kMinSwingTime) continue;
    const float back = -(std::cos(rpy[2]) * foot_force[3 * leg] +
                         std::sin(rpy[2]) * foot_force[3 * leg + 1]);
    // A foot that lands early is pushed back too, but friction cannot exceed
    // the upward force; the face of a step pushes back harder than up.
    if (back > kBumpForce && back > foot_force[3 * leg + 2]) state.bump = 1.0f;
  }
}

// One control tick. foot_leg are the foot positions in the leg frames,
// foot_force the disturbance force on each foot (world frame, 3 per leg; read
// only with bump_reflex), dt the control period (s). Targets are in the world
// frame.
ULA_HD inline FootstepTargets planFootsteps(
    const FootstepConfig& config, FootstepState& state,
    const StateEstimate<float>& estimate, const Vec3<float> foot_leg[4],
    const GaitSchedule& gait, const RlDesiredVelocity& desired,
    const FootstepResiduals& residuals, const float foot_force[12], float dt) {
  const Mat3<float> Rwb = estimate.rBody.transpose();
  const Vec3<float> base_pos = estimate.position;
  const Vec3<float> v_world = estimate.vWorld;

  const Vec3<float> v_body_des(desired.body_velocity[0],
                               desired.body_velocity[1], 0.0f);
  const Vec3<float> v_des_world = Rwb * v_body_des;
  const float yaw_rate_des = desired.body_velocity[2];
  constexpr float kGravity = 9.81f;

  Vec3<float> feet_world[4];
  for (int leg = 0; leg < kLegs; ++leg) {
    feet_world[leg] = base_pos + Rwb * (config.legs.hip[leg] + foot_leg[leg]);
  }

  FootstepTargets targets;
  targets.reset();
  if (config.follow_ground) {
    updateGround(state, gait, feet_world, dt);
    targets.ground_slope = state.ground_slope;
    targets.ground_height =
        state.stance_center[2] +
        state.ground_slope.dot(base_pos.head<2>() -
                               state.stance_center.head<2>());
  }
  if (config.bump_reflex) {
    updateBump(state, gait, estimate.rpy, foot_force, dt);
    targets.bump = state.bump;
  }

  for (int leg = 0; leg < kLegs; ++leg) {
    const Vec3<float>& hip = config.legs.hip[leg];
    const Vec3<float>& foot_world = feet_world[leg];

    const bool was_in_contact = state.previous_contact[leg] > 0.0f;
    const bool leg_in_contact = gait.contact_state[leg] > 0.0f;
    state.previous_contact[leg] = gait.contact_state[leg];
    if (leg_in_contact) {
      targets.pFoot_des[leg] = foot_world;
      continue;  // velocity and acceleration stay zero
    }
    if (was_in_contact) {
      state.swing_start[leg] = foot_world;
    }

    const float stance_duration = gait.stance_duration[leg];
    const float swing_duration = gait.swing_duration[leg] < 1e-3f
                                     ? 1e-3f
                                     : gait.swing_duration[leg];
    const float phase = clampTo(gait.swing_phase[leg], 0.0f, 1.0f);
    const float remaining = (1.0f - phase) * swing_duration;
    const float swing_time_remaining = remaining < 0.0f ? 0.0f : remaining;
    // Nominal foothold: under the thigh joint, i.e. natural stance width.
    Vec3<float> nominal = hip;
    const float side = (leg == 1 || leg == 3) ? 1.0f : -1.0f;
    nominal[1] += side * (config.legs.abad + config.legs.knee_y);
    // Where the hip will be at mid-stance: rotated by +yaw_rate * T / 2,
    // as in ConvexMPCLocomotion (its coordinateRotation is passive, so
    // the -yaw_rate there is an active +yaw_rate here).
    const float turn = yaw_rate_des * stance_duration * 0.5f;
    const float cos_turn = std::cos(turn), sin_turn = std::sin(turn);
    const Vec3<float> p_yaw_corrected(
        cos_turn * nominal[0] - sin_turn * nominal[1],
        sin_turn * nominal[0] + cos_turn * nominal[1], nominal[2]);
    Vec3<float> commanded_velocity_body = Rwb.transpose() * v_des_world;
    commanded_velocity_body[2] = 0.0f;
    Vec3<float> foot_target =
        base_pos + Rwb * (p_yaw_corrected +
                          commanded_velocity_body * swing_time_remaining);

    // Same limit as p_rel_max in ConvexMPCLocomotion.cpp. Policy residuals are
    // added after this clamp and are bounded by residual_xy_scale; the reach
    // clamp below bounds both.
    constexpr float kPRelMax = 0.30f;
    float pfx_rel = v_world[0] * 0.5f * stance_duration +
                    0.03f * (v_world[0] - v_des_world[0]) +
                    (0.5f * base_pos[2] / kGravity) *
                        (v_world[1] * yaw_rate_des);
    float pfy_rel = v_world[1] * 0.5f * stance_duration +
                    0.03f * (v_world[1] - v_des_world[1]) +
                    (0.5f * base_pos[2] / kGravity) *
                        (-v_world[0] * yaw_rate_des);
    // The policy observes the body frame, so its offsets are in body axes:
    // rotate them by the heading.
    const float heading = std::atan2(Rwb(1, 0), Rwb(0, 0));
    const float cos_heading = std::cos(heading);
    const float sin_heading = std::sin(heading);
    const float dx = residuals.offsets[leg][0], dy = residuals.offsets[leg][1];
    pfx_rel = clampTo(pfx_rel, -kPRelMax, kPRelMax) +
              (cos_heading * dx - sin_heading * dy);
    pfy_rel = clampTo(pfy_rel, -kPRelMax, kPRelMax) +
              (sin_heading * dx + cos_heading * dy);

    foot_target[0] += pfx_rel;
    foot_target[1] += pfy_rel;
    foot_target[2] = -0.003f;
    if (config.follow_ground) {
      foot_target[2] += state.stance_center[2] +
                        state.ground_slope.dot(foot_target.head<2>() -
                                               state.stance_center.head<2>());
    }

    // Pull the target toward the hip, sideways and forward only, until the
    // leg can reach it.
    const Vec3<float> hip_world = base_pos + Rwb * hip;
    Vec3<float> rel = foot_target - hip_world;
    // Keep swing targets this far inside the leg's reach, so the knee is not at
    // its limit at touchdown (2 cm keeps it about 0.2 rad clear on the Go2).
    constexpr float kReachMargin = 0.02f;
    const float reach = legReach(config.legs) - kReachMargin;
    const float horizontal_squared = reach * reach - rel[2] * rel[2];
    const float max_horizontal = std::sqrt(
        horizontal_squared < 0.0f ? 0.0f : horizontal_squared);
    const float horizontal = rel.head<2>().norm();
    if (horizontal > max_horizontal) {
      rel.head<2>() *= max_horizontal / horizontal;
      foot_target = hip_world + rel;
    }

    constexpr float kReflexHeight = 0.21f;  // clears a 15 cm step
    float swing_height = residuals.swing_height[leg];
    if (targets.bump > 0.0f && swing_height < kReflexHeight) swing_height = kReflexHeight;
    swingPoint(state.swing_start[leg], foot_target, swing_height, phase,
               swing_duration, targets.pFoot_des[leg], targets.vFoot_des[leg],
               targets.aFoot_des[leg], residuals.lift_first[leg],
               config.swing_pause);
  }
  return targets;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_FOOTSTEPS_HH
