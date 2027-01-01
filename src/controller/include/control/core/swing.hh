/*
 * Foot swing trajectory along cubic Bezier curves. From
 * FootSwingTrajectory.cpp and Interpolation.h of MIT Cheetah-Software.
 */

#ifndef ULA_CONTROL_CORE_SWING_HH
#define ULA_CONTROL_CORE_SWING_HH

#include "control/core/common.hh"

namespace ula::core {

// Cubic Bezier from y0 to yf and its derivatives by x, x in [0, 1].
template <class Y>
ULA_HD Y cubicBezier(const Y& y0, const Y& yf, float x) {
  const Y diff = yf - y0;
  const float bezier = x * x * x + 3.0f * (x * x * (1.0f - x));
  return y0 + bezier * diff;
}

template <class Y>
ULA_HD Y cubicBezierFirstDerivative(const Y& y0, const Y& yf, float x) {
  const Y diff = yf - y0;
  const float bezier = 6.0f * x * (1.0f - x);
  return bezier * diff;
}

template <class Y>
ULA_HD Y cubicBezierSecondDerivative(const Y& y0, const Y& yf, float x) {
  const Y diff = yf - y0;
  const float bezier = 6.0f - 12.0f * x;
  return bezier * diff;
}

// Position, velocity and acceleration of a foot swinging from start to end.
// height is how far it rises above start, reached halfway; phase is 0 to 1;
// swing_time is the length of the swing (s). lift_first is the part of the swing in
// which the foot only rises before it moves ahead; negative, the part at the end in
// which it only sinks.
ULA_HD inline void swingPoint(const Vec3<float>& start, const Vec3<float>& end,
                              float height, float phase, float swing_time,
                              Vec3<float>& p, Vec3<float>& v, Vec3<float>& a,
                              float lift_first = 0.0f) {
  const float moving = 1.0f - std::fabs(lift_first);
  const float ahead = (phase - (lift_first > 0.0f ? lift_first : 0.0f)) / moving;
  const float time = moving * swing_time;
  p = cubicBezier<Vec3<float>>(start, end, clampTo(ahead, 0.0f, 1.0f));
  v.setZero();
  a.setZero();
  if (ahead >= 0.0f && ahead <= 1.0f) {
    v = cubicBezierFirstDerivative<Vec3<float>>(start, end, ahead) / time;
    a = cubicBezierSecondDerivative<Vec3<float>>(start, end, ahead) / (time * time);
  }

  // Height: up to the apex in the first half, down to the end in the second.
  const bool rising = phase < 0.5f;
  const float z0 = rising ? start[2] : start[2] + height;
  const float zf = rising ? start[2] + height : end[2];
  const float x = rising ? phase * 2 : phase * 2 - 1;
  p[2] = cubicBezier<float>(z0, zf, x);
  v[2] = cubicBezierFirstDerivative<float>(z0, zf, x) * 2 / swing_time;
  a[2] = cubicBezierSecondDerivative<float>(z0, zf, x) * 4 /
         (swing_time * swing_time);
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_SWING_HH
