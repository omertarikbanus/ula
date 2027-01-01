/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * Numbers passed between the control stages, on the CPU and the GPU.
 */

#ifndef ULA_CONTROL_CORE_MESSAGES_HH
#define ULA_CONTROL_CORE_MESSAGES_HH

#include <array>

#include "control/core/common.hh"

namespace quadruped {

/**
 * @brief Full state estimate produced by the estimator stack.
 */
template <typename T>
struct StateEstimate {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Vec4<T> contactEstimate = Vec4<T>::Zero();
  Vec3<T> position = Vec3<T>::Zero();
  Vec3<T> vBody = Vec3<T>::Zero();
  Vec4<T> orientation = Vec4<T>::Zero();  // (w, x, y, z)
  Vec3<T> omegaBody = Vec3<T>::Zero();
  Mat3<T> rBody = Mat3<T>::Identity();
  Vec3<T> rpy = Vec3<T>::Zero();
  Vec3<T> omegaWorld = Vec3<T>::Zero();
  Vec3<T> vWorld = Vec3<T>::Zero();
  Vec3<T> aBody = Vec3<T>::Zero();
  Vec3<T> aWorld = Vec3<T>::Zero();
};

struct RlDesiredVelocity {
  Vec3<float> body_velocity = Vec3<float>::Zero();  // [vx, vy, yaw_rate]
  // Policy offset on the commanded stance height (m). Zero for every non-RL
  // path and for toml_fixed mode, so the baseline keeps a constant height.
  float height_residual = 0.0f;
};

struct FootForceTargets {
  Vec3<float> forces[4];

  ULA_HD void reset() {
    for (int leg = 0; leg < 4; ++leg) {
      forces[leg].setZero();
    }
  }
};

struct FootstepResiduals {
  static constexpr float kNominalSwingHeight = 0.10f;
  Vec3<float> offsets[4];
  // Height (m) that each foot rises in its swing above where it left the ground, and
  // the part of the swing in which it only rises before it moves ahead. Negative: it
  // moves ahead first and only sinks in the last part.
  float swing_height[4]{kNominalSwingHeight, kNominalSwingHeight,
                        kNominalSwingHeight, kNominalSwingHeight};
  float lift_first[4]{};

  ULA_HD void reset() {
    for (int leg = 0; leg < 4; ++leg) {
      offsets[leg].setZero();
      swing_height[leg] = kNominalSwingHeight;
      lift_first[leg] = 0.0f;
    }
  }
};

struct GaitSchedule {
  std::array<float, 4> contact_state{{1.f, 1.f, 1.f, 1.f}};
  std::array<float, 4> contact_phase{{0.f, 0.f, 0.f, 0.f}};
  std::array<float, 4> swing_phase{{0.f, 0.f, 0.f, 0.f}};
  std::array<float, 4> stance_duration{{0.f, 0.f, 0.f, 0.f}};
  std::array<float, 4> swing_duration{{0.f, 0.f, 0.f, 0.f}};
  float gait_phase = 0.0f;
  float delta_theta = 0.0f;
};

struct FootstepTargets {
  Vec3<float> pFoot_des[4];
  Vec3<float> vFoot_des[4];
  Vec3<float> aFoot_des[4];
  // The ground under the robot, fitted to the stance feet: its rise per metre
  // along world x and y, and its height under the trunk. Zero (flat ground at
  // z = 0) unless [footstep_planner] follow_ground is on.
  Vec2<float> ground_slope = Vec2<float>::Zero();
  float ground_height = 0.0f;
  // Share of the bump reflex's time left: 1 when a front foot has just hit
  // something, 0 without a recent bump. Zero unless [footstep_planner]
  // bump_reflex is on.
  float bump = 0.0f;

  ULA_HD void reset() {
    for (int i = 0; i < 4; ++i) {
      pFoot_des[i].setZero();
      vFoot_des[i].setZero();
      aFoot_des[i].setZero();
    }
    ground_slope.setZero();
    ground_height = 0.0f;
    bump = 0.0f;
  }
};

}  // namespace quadruped

#endif  // ULA_CONTROL_CORE_MESSAGES_HH
