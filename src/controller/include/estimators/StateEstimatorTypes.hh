/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_STATEESTIMATORTYPES_HH
#define QUADRUPED_STATEESTIMATORTYPES_HH

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>

#include "control/core/messages.hh"

namespace quadruped {

template <typename T>
using Vec3 = Eigen::Matrix<T, 3, 1>;

template <typename T>
using Vec4 = Eigen::Matrix<T, 4, 1>;

template <typename T>
using Mat3 = Eigen::Matrix<T, 3, 3>;

/**
 * @brief Control parameters used by the estimators (ported from Cheetah).
 */
struct RobotControlParameters {
  double controller_dt = 0.002;
  double control_mode = 0.0;
  Vec3<double> stand_kp_cartesian = Vec3<double>(50.0, 50.0, 50.0);
  Vec3<double> stand_kd_cartesian = Vec3<double>(2.5, 2.5, 2.5);
  Vec3<double> max_torque = Vec3<double>(23.7, 23.7, 45.43);
  // Stand-up foot target depth (m); MdlStandUp ramps the commanded foot z
  // from the captured initial pose to -stand_height.
  double stand_height = 0.30;
  double imu_process_noise_position = 0.02;
  double imu_process_noise_velocity = 0.02;
  double foot_process_noise_position = 0.002;
  double foot_sensor_noise_position = 0.001;
  double foot_sensor_noise_velocity = 0.1;
  double foot_height_sensor_noise = 0.001;
  // Where the controller's base state comes from. Three explicit modes, so a
  // run always declares which one it used instead of inferring it from a bool:
  //   kEstimator  - the quadcontrol KF estimate from the (possibly corrupted)
  //                 sensors. The honest setting, and the hardest.
  //   kNoisyTruth - simulator truth perturbed by the configured half-widths.
  //                 Isolates estimator quality from sensor quality: the
  //                 controller sees a known, bounded error with no filter
  //                 dynamics behind it.
  //   kTruth      - simulator truth, unperturbed. The old `cheater_mode = true`.
  enum class StateSource { kEstimator, kNoisyTruth, kTruth };
  StateSource state_source = StateSource::kEstimator;
  // kNoisyTruth half-widths (uniform, resampled per controller tick).
  double truth_noise_position = 0.0;
  double truth_noise_orientation = 0.0;
  double truth_noise_velocity = 0.0;
  double truth_noise_angular_velocity = 0.0;
  unsigned int truth_noise_seed = 1001;
  bool use_rc = false;
};

/**
 * @brief Quaternion helper utilities (Eigen-based reimplementation).
 */
namespace ori {

// Rotation matrix of a body->world quaternion q (v_world = R v_body),
// returned in the MIT Cheetah convention as the WORLD->BODY transform
// (v_body = R v_world). This mirrors ori::quaternionToRotationMatrix in
// math/orientation_tools.h, which also transposes: the MIT estimator and
// controller math is written against rBody = world->body
// (vBody = rBody * vWorld, footWorld = position + rBody^T * p_body), so the
// transpose is part of the contract. Returning the untransposed matrix here
// silently flips every one of those products.
template <typename T>
Mat3<T> quaternionToRotationMatrix(const Vec4<T>& qvec) {
  Eigen::Quaternion<T> q(qvec(0), qvec(1), qvec(2), qvec(3));
  q.normalize();
  return q.toRotationMatrix().transpose();
}

template <typename T>
Vec4<T> quaternionToVector(const Eigen::Quaternion<T>& q) {
  Eigen::Quaternion<T> qn = q.normalized();
  return Vec4<T>(qn.w(), qn.x(), qn.y(), qn.z());
}

template <typename T>
Vec4<T> rpyToQuat(const Vec3<T>& rpy) {
  Eigen::AngleAxis<T> roll(rpy(0), Vec3<T>::UnitX());
  Eigen::AngleAxis<T> pitch(rpy(1), Vec3<T>::UnitY());
  Eigen::AngleAxis<T> yaw(rpy(2), Vec3<T>::UnitZ());
  Eigen::Quaternion<T> q = yaw * pitch * roll;
  return quaternionToVector(q);
}

}  // namespace ori

}  // namespace quadruped

#endif  // QUADRUPED_STATEESTIMATORTYPES_HH
