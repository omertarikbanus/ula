/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * Shared by the control functions in this directory. They compile for the CPU
 * and the GPU: fixed sizes, no allocation, virtual functions, exceptions,
 * globals, printing or random numbers. The rotation helpers follow
 * math/orientation_tools.h (MIT Cheetah-Software).
 */

#ifndef ULA_CONTROL_CORE_COMMON_HH
#define ULA_CONTROL_CORE_COMMON_HH

#include <cmath>

#include "types/cppTypes.h"

#ifdef __CUDACC__
#define ULA_HD __host__ __device__
#else
#define ULA_HD
#endif

namespace ula::core {

constexpr int kLegs = 4;  // order FR, FL, HR, HL

template <class T>
ULA_HD T clampTo(T x, T low, T high) {
  return x < low ? low : (x > high ? high : x);
}

// World-to-body rotation (v_body = R v_world) of a (w, x, y, z) unit quaternion.
template <class T>
ULA_HD Mat3<T> rotationFromQuat(const Quat<T>& q) {
  const T w = q[0], x = q[1], y = q[2], z = q[3];
  Mat3<T> r;
  r(0, 0) = 1 - 2 * (y * y + z * z);
  r(1, 0) = 2 * (x * y - w * z);
  r(2, 0) = 2 * (x * z + w * y);
  r(0, 1) = 2 * (x * y + w * z);
  r(1, 1) = 1 - 2 * (x * x + z * z);
  r(2, 1) = 2 * (y * z - w * x);
  r(0, 2) = 2 * (x * z - w * y);
  r(1, 2) = 2 * (y * z + w * x);
  r(2, 2) = 1 - 2 * (x * x + y * y);
  return r;
}

// World-to-body rotation of roll, pitch and yaw (applied in the order yaw,
// pitch, roll).
template <class T>
ULA_HD Mat3<T> rotationFromRpy(const Vec3<T>& rpy) {
  const T sr = std::sin(rpy[0]), cr = std::cos(rpy[0]);
  const T sp = std::sin(rpy[1]), cp = std::cos(rpy[1]);
  const T sy = std::sin(rpy[2]), cy = std::cos(rpy[2]);
  Mat3<T> r;
  r(0, 0) = cp * cy;
  r(0, 1) = cp * sy;
  r(0, 2) = -sp;
  r(1, 0) = sr * sp * cy - cr * sy;
  r(1, 1) = sr * sp * sy + cr * cy;
  r(1, 2) = sr * cp;
  r(2, 0) = cr * sp * cy + sr * sy;
  r(2, 1) = cr * sp * sy - sr * cy;
  r(2, 2) = cr * cp;
  return r;
}

// Quaternion (w, x, y, z) of the same rotation, yaw * pitch * roll.
template <class T>
ULA_HD Quat<T> quatFromRpy(const Vec3<T>& rpy) {
  const T sr = std::sin(rpy[0] / 2), cr = std::cos(rpy[0] / 2);
  const T sp = std::sin(rpy[1] / 2), cp = std::cos(rpy[1] / 2);
  const T sy = std::sin(rpy[2] / 2), cy = std::cos(rpy[2] / 2);
  return Quat<T>(cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                 cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy);
}

template <class T>
ULA_HD Mat3<T> crossMatrix(const Vec3<T>& v) {
  Mat3<T> m;
  m(0, 0) = 0;
  m(0, 1) = -v[2];
  m(0, 2) = v[1];
  m(1, 0) = v[2];
  m(1, 1) = 0;
  m(1, 2) = -v[0];
  m(2, 0) = -v[1];
  m(2, 1) = v[0];
  m(2, 2) = 0;
  return m;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_COMMON_HH
