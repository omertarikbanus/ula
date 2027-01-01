/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * The base state estimate: orientation from the IMU, and position and velocity
 * from a Kalman filter on the leg kinematics, or the simulator's truth. The
 * filter follows PositionVelocityEstimator of MIT Cheetah-Software; here it is
 * split into one 6-state filter per world axis (the axes do not interact), with
 * one scalar update per measurement.
 */

#ifndef ULA_CONTROL_CORE_BASE_STATE_HH
#define ULA_CONTROL_CORE_BASE_STATE_HH

#include "control/core/common.hh"
#include "control/core/messages.hh"

namespace ula::core {

using quadruped::StateEstimate;

template <class T>
struct BaseFilterConfig {
  T dt, imu_position_noise, imu_velocity_noise, foot_process_noise,
      foot_position_noise, foot_velocity_noise, foot_height_noise;
};

// World frame. P_xy and P_z are the covariances of one axis' state
// (position, velocity, the four feet).
template <class T>
struct BaseFilterState {
  Vec3<T> position, velocity, foot[4];
  T P_xy[6][6], P_z[6][6];  // x and y share one P
};

namespace detail {

// (w, x, y, z) scaled to unit length; zero stays zero.
template <class T>
ULA_HD Quat<T> unitQuat(const Quat<T>& q) {
  const T n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
  Quat<T> out = q;
  if (n2 > 0) {
    const T n = std::sqrt(n2);
    for (int i = 0; i < 4; ++i) out[i] = q[i] / n;
  }
  return out;
}

// Roll, pitch and yaw (ZYX order) of a quaternion.
template <class T>
ULA_HD Vec3<T> rpyFromQuat(const Quat<T>& quat) {
  const Quat<T> q = unitQuat<T>(quat);
  const T w = q[0], x = q[1], y = q[2], z = q[3];
  Vec3<T> rpy;
  rpy[0] = std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
  const T sinp = 2 * (w * y - z * x);
  if (std::abs(sinp) >= 1) {
    rpy[1] = std::copysign(static_cast<T>(1.57079632679489661923), sinp);
  } else {
    rpy[1] = std::asin(sinp);
  }
  rpy[2] = std::atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  return rpy;
}

// P <- A P A' + Q for one axis; A adds dt * velocity to the position.
template <class T>
ULA_HD void predictCovariance(T P[6][6], T dt, const T q[6]) {
  for (int c = 0; c < 6; ++c) P[0][c] += dt * P[1][c];
  for (int r = 0; r < 6; ++r) P[r][0] += dt * P[r][1];
  for (int i = 0; i < 6; ++i) P[i][i] += q[i];
}

// Update with the scalar measurement y = x[u] - x[w] (w < 0: y = x[u]) of
// noise variance r, for the `axes` states that share P.
template <class T>
ULA_HD void scalarUpdate(T P[6][6], T x[][6], int axes, int u, int w,
                         const T* y, T r) {
  T h[6];
  for (int k = 0; k < 6; ++k) h[k] = w < 0 ? P[k][u] : P[k][u] - P[k][w];
  const T s = (w < 0 ? h[u] : h[u] - h[w]) + r;
  for (int axis = 0; axis < axes; ++axis) {
    const T predicted = w < 0 ? x[axis][u] : x[axis][u] - x[axis][w];
    const T innovation = y[axis] - predicted;
    for (int k = 0; k < 6; ++k) x[axis][k] += h[k] / s * innovation;
  }
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) P[i][j] -= h[i] * h[j] / s;
  }
}

template <class T>
ULA_HD void symmetrize(T P[6][6]) {
  for (int i = 0; i < 6; ++i) {
    for (int j = i + 1; j < 6; ++j) {
      P[i][j] = P[j][i] = (P[i][j] + P[j][i]) / 2;
    }
  }
}

}  // namespace detail

// Sets the orientation, angular velocity and acceleration from the IMU. The
// world frame is the IMU's.
template <class T>
ULA_HD void setOrientation(StateEstimate<T>& estimate, const Quat<T>& imu,
                           const Vec3<T>& gyro, const Vec3<T>& accelerometer) {
  estimate.orientation = detail::unitQuat<T>(imu);
  estimate.rBody = rotationFromQuat<T>(estimate.orientation);
  estimate.rpy = detail::rpyFromQuat<T>(estimate.orientation);
  estimate.omegaBody = gyro;
  estimate.omegaWorld = estimate.rBody.transpose() * estimate.omegaBody;
  estimate.aBody = accelerometer;
  estimate.aWorld = estimate.rBody.transpose() * estimate.aBody;
}

// Starts the filter at a known base state, the feet where the leg kinematics
// put them, with the initial covariance. r_body is world-to-body.
template <class T>
ULA_HD void resetBaseFilter(BaseFilterState<T>& filter,
                            const Vec3<T>& position, const Vec3<T>& velocity,
                            const Mat3<T>& r_body, const Vec3<T> foot_body[4]) {
  filter.position = position;
  filter.velocity = velocity;
  const Mat3<T> r_world = r_body.transpose();
  for (int leg = 0; leg < kLegs; ++leg) {
    filter.foot[leg] = position + r_world * foot_body[leg];
  }
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      filter.P_xy[i][j] = filter.P_z[i][j] = i == j ? T(100) : T(0);
    }
  }
}

// One filter tick. Reads rBody, omegaBody and aWorld of the estimate (see
// setOrientation) and sets its position, vWorld, vBody and contactEstimate.
// contactEstimate is the phase the filter used; with a contact override the
// caller writes the override there afterwards.
// contact_probability may be null; foot_body is measured from the trunk's
// origin and foot_velocity is its rate in the body frame.
// A number that is not finite would stay in the filter for good: such a tick is
// skipped, and the position and velocity stay as they were.
// Never inlined: nvcc 12.6 then reads foot_velocity[0] from the wrong memory.
template <class T>
__attribute__((noinline)) ULA_HD void stepBaseFilter(const BaseFilterConfig<T>& config,
                           BaseFilterState<T>& filter,
                           StateEstimate<T>& estimate,
                           const Vec3<T> foot_body[4],
                           const Vec3<T> foot_velocity[4],
                           const Vec4<T>& contact_phase,
                           const Vec4<T>* contact_probability) {
  bool finite = detail::isFinite(estimate.rBody) &&
                detail::isFinite(estimate.omegaBody) &&
                detail::isFinite(estimate.aWorld) &&
                (!contact_probability || detail::isFinite(*contact_probability));
  for (int leg = 0; leg < kLegs; ++leg) {
    finite = finite && detail::isFinite(foot_body[leg]) &&
             detail::isFinite(foot_velocity[leg]);
  }
  if (!finite) {
    estimate.contactEstimate = contact_phase;
    estimate.position = filter.position;
    estimate.vWorld = filter.velocity;
    estimate.vBody = estimate.rBody * estimate.vWorld;
    return;
  }

  const T dt = config.dt;
  const Mat3<T> r_world = estimate.rBody.transpose();
  Vec3<T> acceleration = estimate.aWorld;
  acceleration[2] += static_cast<T>(-9.81);

  // Measurements, from the state before the prediction.
  const T q_position = dt / T(20) * config.imu_position_noise;
  const T q_velocity = dt * static_cast<T>(9.8) / T(20) *
                       config.imu_velocity_noise;
  T q[6] = {q_position, q_velocity, 0, 0, 0, 0};
  T r_velocity[4], r_height[4];
  Vec3<T> y_position[4], y_velocity[4];
  T y_height[4];
  for (int leg = 0; leg < kLegs; ++leg) {
    const Vec3<T> p_f = r_world * foot_body[leg];
    const Vec3<T> dp_f = r_world * (estimate.omegaBody.cross(foot_body[leg]) +
                                    foot_velocity[leg]);

    // Trust ramps up and down over the ends of the stance phase.
    const T window = static_cast<T>(0.2);
    const T phase = contact_phase[leg] > T(1) ? T(1) : contact_phase[leg];
    T trust = 1;
    if (phase < window) {
      trust = phase / window;
    } else if (phase > (T(1) - window)) {
      trust = (T(1) - phase) / window;
    }
    if (contact_probability) {
      // Half the schedule, half the measured contact probability.
      trust = T(0.5) * trust + T(0.5) * (*contact_probability)[leg];
    }
    const T suspect = T(1) + (T(1) - trust) * T(100);

    q[2 + leg] = dt * config.foot_process_noise * suspect;
    r_velocity[leg] = config.foot_velocity_noise * suspect;
    r_height[leg] = config.foot_height_noise * suspect;

    y_position[leg] = -p_f;
    y_velocity[leg] = (T(1) - trust) * filter.velocity + trust * (-dp_f);
    y_height[leg] = (T(1) - trust) * (filter.position[2] + p_f[2]);
  }

  // x and y are filtered relative to where the base was, so that in float the
  // small corrections are not lost far from the origin.
  const T origin[2] = {filter.position[0], filter.position[1]};
  for (int group = 0; group < 2; ++group) {  // {x, y}, then {z}
    const int first = group == 0 ? 0 : 2;
    const int axes = group == 0 ? 2 : 1;
    T (&P)[6][6] = group == 0 ? filter.P_xy : filter.P_z;

    T x[2][6];
    for (int axis = 0; axis < axes; ++axis) {
      const int w = first + axis;
      const T o = group == 0 ? origin[axis] : T(0);
      x[axis][0] = filter.position[w] - o;
      x[axis][1] = filter.velocity[w];
      for (int leg = 0; leg < kLegs; ++leg) {
        x[axis][2 + leg] = filter.foot[leg][w] - o;
      }
      x[axis][0] += dt * x[axis][1];
      x[axis][1] += dt * acceleration[w];
    }
    detail::predictCovariance(P, dt, q);

    T y[2];
    for (int leg = 0; leg < kLegs; ++leg) {
      // base - foot
      for (int axis = 0; axis < axes; ++axis) y[axis] = y_position[leg][first + axis];
      detail::scalarUpdate(P, x, axes, 0, 2 + leg, y, config.foot_position_noise);
      // base velocity
      for (int axis = 0; axis < axes; ++axis) y[axis] = y_velocity[leg][first + axis];
      detail::scalarUpdate(P, x, axes, 1, -1, y, r_velocity[leg]);
      // foot height
      if (group == 1) {
        y[0] = y_height[leg];
        detail::scalarUpdate(P, x, axes, 2 + leg, -1, y, r_height[leg]);
      }
    }
    detail::symmetrize(P);

    for (int axis = 0; axis < axes; ++axis) {
      const int w = first + axis;
      const T o = group == 0 ? origin[axis] : T(0);
      filter.position[w] = o + x[axis][0];
      filter.velocity[w] = x[axis][1];
      for (int leg = 0; leg < kLegs; ++leg) {
        filter.foot[leg][w] = o + x[axis][2 + leg];
      }
    }
  }

  // Keep the horizontal position's variance from growing without bound: drop
  // its correlations and shrink it. P_xy[0][0]^2 is the determinant of the
  // x-y position block.
  if (filter.P_xy[0][0] * filter.P_xy[0][0] > static_cast<T>(0.000001)) {
    for (int i = 1; i < 6; ++i) filter.P_xy[0][i] = filter.P_xy[i][0] = 0;
    filter.P_xy[0][0] /= T(10);
  }

  estimate.contactEstimate = contact_phase;
  estimate.position = filter.position;
  estimate.vWorld = filter.velocity;
  estimate.vBody = estimate.rBody * estimate.vWorld;
}

// The simulator's base state in place of the estimate, with `noise` added:
// position 3, roll-pitch-yaw 3, velocity 3, angular velocity 3. With zero
// roll-pitch-yaw noise the orientation is taken as given. The acceleration and
// contact estimate are left as they are.
template <class T>
ULA_HD void setTruth(StateEstimate<T>& estimate, const Vec3<T>& position,
                     const Quat<T>& orientation, const Vec3<T>& v_world,
                     const Vec3<T>& omega_body, const T noise[12]) {
  for (int i = 0; i < 3; ++i) estimate.position[i] = position[i] + noise[i];
  estimate.orientation = orientation;
  estimate.rpy = detail::rpyFromQuat<T>(orientation);
  if (noise[3] != 0 || noise[4] != 0 || noise[5] != 0) {
    for (int i = 0; i < 3; ++i) estimate.rpy[i] += noise[3 + i];
    estimate.orientation = detail::unitQuat<T>(quatFromRpy<T>(estimate.rpy));
  }
  estimate.rBody = rotationFromQuat<T>(detail::unitQuat<T>(estimate.orientation));
  for (int i = 0; i < 3; ++i) estimate.vWorld[i] = v_world[i] + noise[6 + i];
  estimate.vBody = estimate.rBody * estimate.vWorld;
  for (int i = 0; i < 3; ++i) estimate.omegaBody[i] = omega_body[i] + noise[9 + i];
  estimate.omegaWorld = estimate.rBody.transpose() * estimate.omegaBody;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_BASE_STATE_HH
