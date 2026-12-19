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
  resolveModules_();
}

void MdlFootstepPlanner::uninit() {}

void MdlFootstepPlanner::activate() {
  reset_();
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
  constexpr float kSwingHeight = 0.10f;

  FootstepTargets targets{};
  targets.reset();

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
    const Eigen::Vector3f foot_body = hip + foot_local;
    const Eigen::Vector3f foot_world =
        base_pos + Rwb * foot_body;

    const bool was_in_contact = prev_contact_state_[leg] > 0.0f;
    const bool leg_in_contact = gait.contact_state[leg] > 0.0f;
    if (was_in_contact && !leg_in_contact) {
      auto& swing_traj = swing_traj_[leg];
      swing_traj.setInitialPosition(foot_world);
      swing_traj.setHeight(kSwingHeight);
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

      // Matched to the MPC arm's p_rel_max (ConvexMPCLocomotion.cpp:330).
      // This was 0.15 -- "the historical RL training envelope" -- which left
      // the analytic capture-point correction half as reactive as the MPC's
      // on the identical quantity, and the forward direction was the only one
      // where Kim beat the learned arm (100% vs 60% survival at a 2.5 m/s
      // forward kick, 20260913_ours_add_v1_n30). Policy residuals are still
      // added after this clamp and are bounded separately by
      // residual_xy_scale, so widening it moves the PRIOR the policy corrects,
      // not the policy's own authority. The reach clamp below bounds both.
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
      swing_traj.setHeight(kSwingHeight);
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

void MdlFootstepPlanner::setDesiredVelocity(const RlDesiredVelocity& desired) {
  _desired = desired;
  _has_desired = true;
}

void MdlFootstepPlanner::setFootstepResiduals(
    const FootstepResiduals& residuals) {
  _residuals = residuals;
  _has_residuals = true;
}

bool MdlFootstepPlanner::getFootstepTargets(FootstepTargets& out) const {
  if (!_has_targets) return false;
  out = _targets;
  return true;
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
}

void MdlFootstepPlanner::reset_() {
  prev_contact_state_ = {{1.f, 1.f, 1.f, 1.f}};
  for (auto& traj : swing_traj_) {
    traj.setHeight(0.10f);
    traj.setInitialPosition(::Vec3<float>::Zero());
    traj.setFinalPosition(::Vec3<float>::Zero());
  }
  _has_targets = false;
  _has_desired = false;
  _has_residuals = false;
}

}  // namespace quadruped
