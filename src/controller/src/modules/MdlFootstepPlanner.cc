/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlFootstepPlanner.hh"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "controllers/LegController.h"
#include "modules/MdlCtGaitScheduler.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlStateEstimator.hh"
#include "modules/MdlWBIC.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

namespace {

// Keep swing targets this far inside the leg's reach, so the knee is not at
// its limit at touchdown (2 cm keeps it about 0.2 rad clear on the Go2).
constexpr float kReachMargin = 0.02f;

// Farthest the foot can be from the abad joint: the thigh-to-foot distance is
// largest at the knee's straightest limit, and the leg plane sits
// abad + knee-y offset from the abad axis.
float legReach(const Quadruped<float>& quad) {
  const float l2 = quad._hipLinkLength;
  const float l3 = quad._kneeLinkLength;
  const float d = quad._abadLinkLength + quad._kneeLinkY_offset;
  return std::sqrt(l2 * l2 + l3 * l3 +
                   2.0f * l2 * l3 * std::cos(quad._kneeLowerLimit) + d * d);
}

}  // namespace

MdlFootstepPlanner::MdlFootstepPlanner()
    : Module(FOOTSTEPPLANNER_NAME, 0, MULTI_USER) {
  reset_();
}

void MdlFootstepPlanner::init() {
  reset_();
  loadConfig_();
  resolveModules_();
}

void MdlFootstepPlanner::uninit() {}

void MdlFootstepPlanner::activate() {
  reset_();
  loadConfig_();
  resolveModules_();
}

void MdlFootstepPlanner::deactivate() {}

void MdlFootstepPlanner::update() {
  resolveModules_();

  if (!_gait_scheduler || !_leg_controller_module || !_state_estimator) {
    _has_targets = false;
    return;
  }

  if (!_gait_scheduler->hasSchedule()) {
    _has_targets = false;
    return;
  }
  const GaitSchedule& gait = _gait_scheduler->gaitSchedule();

  auto* leg_controller = _leg_controller_module->legController();
  if (!leg_controller) {
    _has_targets = false;
    return;
  }

  const StateEstimate<float>& state =
      _state_estimator->getCheetahStateEstimate();

  RlDesiredVelocity desired = _has_desired ? _desired : RlDesiredVelocity{};
  if (!_has_desired) {
    desired.body_velocity.setZero();
  }

  FootstepResiduals residuals = _has_residuals ? _residuals : FootstepResiduals{};
  if (!_has_residuals) {
    residuals.reset();
  }

  const Eigen::Matrix3f Rwb = state.rBody.transpose();
  const Eigen::Vector3f base_pos = state.position;
  const Eigen::Vector3f v_world = state.vWorld;

  const Eigen::Vector3f v_body_des(desired.body_velocity[0],
                                   desired.body_velocity[1], 0.0f);
  const Eigen::Vector3f v_des_world = Rwb * v_body_des;
  const float yaw_rate_des = desired.body_velocity[2];
  constexpr float kGravity = 9.81f;

  std::array<Eigen::Vector3f, kNumLegs> hips;
  std::array<Eigen::Vector3f, kNumLegs> feet_world;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const auto& leg_data = leg_controller->datas[leg];
    Eigen::Vector3f foot_local(static_cast<float>(leg_data.p[0]),
                               static_cast<float>(leg_data.p[1]),
                               static_cast<float>(leg_data.p[2]));
    Eigen::Vector3f hip = Eigen::Vector3f::Zero();
    if (leg_data.quadruped) {
      const auto hip_loc = leg_data.quadruped->getHipLocation(leg);
      hip[0] = hip_loc[0];
      hip[1] = hip_loc[1];
      hip[2] = hip_loc[2];
    }
    hips[leg] = hip;
    feet_world[leg] = base_pos + Rwb * (hip + foot_local);
  }

  FootstepTargets targets{};
  targets.reset();
  if (_follow_ground) {
    updateGround_(gait, feet_world);
    targets.ground_slope = _ground_slope;
    targets.ground_height =
        _stance_center[2] +
        _ground_slope.dot(base_pos.head<2>() - _stance_center.head<2>());
  }
  float swing_height = residuals.swing_height;
  if (_bump_reflex) {
    updateBump_(gait, state.rpy);
    targets.bump = _bump;
    constexpr float kReflexHeight = 0.21f;  // clears a 15 cm step
    if (_bump > 0.0f) swing_height = std::max(swing_height, kReflexHeight);
  }

  for (int leg = 0; leg < kNumLegs; ++leg) {
    const auto& leg_data = leg_controller->datas[leg];
    const Eigen::Vector3f& hip = hips[leg];
    const Eigen::Vector3f& foot_world = feet_world[leg];

    const bool was_in_contact = prev_contact_state_[leg] > 0.0f;
    const bool leg_in_contact = gait.contact_state[leg] > 0.0f;
    if (was_in_contact && !leg_in_contact) {
      auto& swing_traj = swing_traj_[leg];
      swing_traj.setInitialPosition(foot_world);
      swing_traj.setHeight(swing_height);
    }

    if (!leg_in_contact) {
      auto& swing_traj = swing_traj_[leg];
      const float stance_duration = gait.stance_duration[leg];
      const float swing_duration = std::max(gait.swing_duration[leg], 1e-3f);
      const float clamped_phase =
          std::clamp(gait.swing_phase[leg], 0.0f, 1.0f);
      const float swing_time_remaining =
          std::max((1.0f - clamped_phase) * swing_duration, 0.0f);
      // Nominal foothold: under the thigh joint, i.e. natural stance width.
      Eigen::Vector3f nominal = hip;
      if (leg_data.quadruped) {
        nominal[1] += Quadruped<float>::getSideSign(leg) *
                      (leg_data.quadruped->_abadLinkLength +
                       leg_data.quadruped->_kneeLinkY_offset);
      }
      // Where the hip will be at mid-stance: rotated by +yaw_rate * T / 2,
      // as in ConvexMPCLocomotion (its coordinateRotation is passive, so
      // the -yaw_rate there is an active +yaw_rate here).
      const Eigen::AngleAxisf yaw_correction(
          yaw_rate_des * stance_duration * 0.5f,
          Eigen::Vector3f::UnitZ());
      const Eigen::Vector3f p_yaw_corrected = yaw_correction * nominal;
      Eigen::Vector3f commanded_velocity_body = Rwb.transpose() * v_des_world;
      commanded_velocity_body[2] = 0.0f;
      Eigen::Vector3f foot_target_world =
          base_pos +
          Rwb * (p_yaw_corrected +
                 commanded_velocity_body * swing_time_remaining);

      // Same limit as p_rel_max in ConvexMPCLocomotion.cpp. Policy residuals are
      // added after this clamp and are bounded by residual_xy_scale; the reach
      // clamp below bounds both.
      constexpr float kPRelMax = 0.30f;
      float pfx_rel =
          v_world[0] * 0.5f * stance_duration +
          0.03f * (v_world[0] - v_des_world[0]) +
          (0.5f * base_pos[2] / kGravity) *
              (v_world[1] * yaw_rate_des);
      float pfy_rel =
          v_world[1] * 0.5f * stance_duration +
          0.03f * (v_world[1] - v_des_world[1]) +
          (0.5f * base_pos[2] / kGravity) *
              (-v_world[0] * yaw_rate_des);
      // The policy observes the body frame, so its offsets are in body axes:
      // rotate them by the heading.
      const Eigen::Vector2f residual_world =
          Eigen::Rotation2Df(std::atan2(Rwb(1, 0), Rwb(0, 0))) *
          Eigen::Vector2f(residuals.offsets[leg][0], residuals.offsets[leg][1]);
      pfx_rel = std::clamp(pfx_rel, -kPRelMax, kPRelMax) + residual_world[0];
      pfy_rel = std::clamp(pfy_rel, -kPRelMax, kPRelMax) + residual_world[1];

      foot_target_world[0] += pfx_rel;
      foot_target_world[1] += pfy_rel;
      foot_target_world[2] = -0.003f;
      if (_follow_ground) {
        foot_target_world[2] += _stance_center[2] +
                                _ground_slope.dot(foot_target_world.head<2>() -
                                                  _stance_center.head<2>());
      }

      // Pull the target toward the hip, sideways and forward only, until the
      // leg can reach it.
      if (leg_data.quadruped) {
        const Eigen::Vector3f hip_world = base_pos + Rwb * hip;
        Eigen::Vector3f rel = foot_target_world - hip_world;
        const float reach = legReach(*leg_data.quadruped) - kReachMargin;
        const float max_horizontal =
            std::sqrt(std::max(reach * reach - rel[2] * rel[2], 0.0f));
        const float horizontal = rel.head<2>().norm();
        if (horizontal > max_horizontal) {
          rel.head<2>() *= max_horizontal / horizontal;
          foot_target_world = hip_world + rel;
        }
      }

      swing_traj.setFinalPosition(foot_target_world);
      swing_traj.setHeight(swing_height);
      swing_traj.computeSwingTrajectoryBezier(clamped_phase, swing_duration);

      const ::Vec3<float>& pos = swing_traj.getPosition();
      const ::Vec3<float>& vel = swing_traj.getVelocity();
      const ::Vec3<float>& acc = swing_traj.getAcceleration();
      for (int axis = 0; axis < 3; ++axis) {
        targets.pFoot_des[leg][axis] = pos[axis];
        targets.vFoot_des[leg][axis] = vel[axis];
        targets.aFoot_des[leg][axis] = acc[axis];
      }
    } else {
      for (int axis = 0; axis < 3; ++axis) {
        targets.pFoot_des[leg][axis] = foot_world[axis];
        targets.vFoot_des[leg][axis] = 0.0f;
        targets.aFoot_des[leg][axis] = 0.0f;
      }
    }
  }

  prev_contact_state_ = gait.contact_state;
  _targets = targets;
  _has_targets = true;
}

// Fits the ground's slope to the feet in stance, from the joint angles and the
// trunk's attitude alone. A trot has two feet down at a time, which show the
// slope along one diagonal only, so the estimate moves a little towards the
// current feet at every tick and the two diagonals complete it.
void MdlFootstepPlanner::updateGround_(
    const GaitSchedule& gait,
    const std::array<Eigen::Vector3f, kNumLegs>& foot_world) {
  Eigen::Vector3f center = Eigen::Vector3f::Zero();
  int stance = 0;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    if (gait.contact_state[leg] > 0.0f) {
      center += foot_world[leg];
      ++stance;
    }
  }
  if (stance < 2) return;
  center /= static_cast<float>(stance);
  _stance_center = center;

  Eigen::Vector2f step = Eigen::Vector2f::Zero();
  float spread = 0.0f;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    if (gait.contact_state[leg] <= 0.0f) continue;
    const Eigen::Vector3f d = foot_world[leg] - center;
    step += (d[2] - _ground_slope.dot(d.head<2>())) * d.head<2>();
    spread += d.head<2>().squaredNorm();
  }
  if (spread < 1e-4f) return;
  const float dt = static_cast<float>(CLOCK_TO_SEC(_mgr->getStepPeriod()));
  // Long enough to smooth out single steps: on 10 cm stairs 0.2 s made the
  // trunk rock and the robot fall far more often than 0.8 s.
  constexpr float kFilterTime = 0.8f;
  _ground_slope += dt / kFilterTime / spread * step;
  constexpr float kMaxSlope = 0.7f;  // 35 degrees
  const float slope = _ground_slope.norm();
  if (slope > kMaxSlope) _ground_slope *= kMaxSlope / slope;
}

// The bump reflex. A front foot that is pushed back in mid-swing has hit
// something, such as a stair, so for the next two seconds all feet step high.
// Not while the trunk points down: high steps make the robot tip over there.
void MdlFootstepPlanner::updateBump_(const GaitSchedule& gait,
                                     const Vec3<float>& rpy) {
  constexpr float kReflexTime = 2.0f;       // s
  constexpr float kBumpForce = 60.0f;       // N
  constexpr float kMinSwingTime = 0.04f;    // s, to be clear of the lift-off
  constexpr float kPitchFilterTime = 0.2f;  // s
  constexpr float kPitchDown = 0.105f;      // rad, 6 degrees
  const float dt = static_cast<float>(CLOCK_TO_SEC(_mgr->getStepPeriod()));
  _pitch += dt / kPitchFilterTime * (rpy[1] - _pitch);
  if (_pitch > kPitchDown) {
    _bump = 0.0f;
    return;
  }
  _bump = std::max(_bump - dt / kReflexTime, 0.0f);
  if (!_wbic) return;
  const std::array<float, 12> force = _wbic->distLegForce();
  for (int leg = 0; leg < 2; ++leg) {  // the front legs
    const float swing_time = gait.swing_phase[leg] * gait.swing_duration[leg];
    if (gait.contact_state[leg] > 0.0f || swing_time < kMinSwingTime) continue;
    const float back = -(std::cos(rpy[2]) * force[3 * leg] +
                         std::sin(rpy[2]) * force[3 * leg + 1]);
    // A foot that lands early is pushed back too, but friction cannot exceed
    // the upward force; the face of a step pushes back harder than up.
    if (back > kBumpForce && back > force[3 * leg + 2]) _bump = 1.0f;
  }
}

void MdlFootstepPlanner::loadConfig_() {
  rtcore::ConfigTable cfg;
  if (!_mgr || !_mgr->getConfigTable("footstep_planner", cfg)) return;
  _follow_ground = cfg.getBool("follow_ground", false);
  _bump_reflex = cfg.getBool("bump_reflex", false);
}

void MdlFootstepPlanner::setDesiredVelocity(const RlDesiredVelocity& desired) {
  _desired = desired;
  _has_desired = true;
}

void MdlFootstepPlanner::setFootstepResiduals(
    const FootstepResiduals& residuals) {
  _residuals = residuals;
  _has_residuals = true;
}

void MdlFootstepPlanner::resolveModules_() {
  if (!_mgr) return;
  if (!_gait_scheduler) {
    _gait_scheduler = dynamic_cast<MdlCtGaitScheduler*>(
        _mgr->findModule(CTGAITSCHEDULER_NAME, 0));
  }
  if (!_leg_controller_module) {
    _leg_controller_module = dynamic_cast<MdlLegController*>(
        _mgr->findModule(LEGCONTROLLER_NAME, 0));
  }
  if (!_state_estimator) {
    _state_estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
  if (!_wbic) {
    _wbic = dynamic_cast<MdlWBIC*>(_mgr->findModule(WBICMODULE_NAME, 0));
  }
}

void MdlFootstepPlanner::reset_() {
  prev_contact_state_ = {{1.f, 1.f, 1.f, 1.f}};
  for (auto& traj : swing_traj_) {
    traj.setHeight(FootstepResiduals::kNominalSwingHeight);
    traj.setInitialPosition(::Vec3<float>::Zero());
    traj.setFinalPosition(::Vec3<float>::Zero());
  }
  _ground_slope.setZero();
  _stance_center.setZero();
  _bump = 0.0f;
  _pitch = 0.0f;
  _has_targets = false;
  _has_desired = false;
  _has_residuals = false;
}

}  // namespace quadruped
