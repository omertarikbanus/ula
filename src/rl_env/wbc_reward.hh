/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * Reward and fall rule of the locomotion environment, for the CPU and the GPU.
 */

#ifndef ULA_RL_ENV_WBC_REWARD_HH_
#define ULA_RL_ENV_WBC_REWARD_HH_

#include <cmath>

#include "control/core/action.hh"
#include "control/core/common.hh"

namespace ula::env {

constexpr int kRewardTerms = 9;
constexpr int kPhaseDeltaIndex = 24;

// The fall rule `common_fall_v1`, which evaluation scores on and the joint-PD
// arm trains against: trunk contact above 1 N, roll past 0.8 rad or pitch past
// 1.0 rad, or a state that is not finite. Training on another rule, such as a
// height band, would count a robot as a success that evaluation counts as fallen.
constexpr float kFallContactForceN = 1.0f;
constexpr float kFallRollRad = 0.8f;
constexpr float kFallPitchRad = 1.0f;

// w of the attitude relative to the ground, whose slope is (dz/dx, dz/dy).
template <class T>
ULA_HD T upright(const Vec4<T>& orientation, const Vec2<T>& slope) {
  if (slope[0] == T(0) && slope[1] == T(0)) return orientation[0];
  // The shortest rotation of the ground's normal to +z, times the attitude.
  const T nz = T(1) / std::sqrt(T(1) + slope.squaredNorm());
  const T w = std::sqrt((T(1) + nz) / T(2));
  const T x = -slope[1] * nz / (T(2) * w), y = slope[0] * nz / (T(2) * w);
  return w * orientation[0] - x * orientation[1] - y * orientation[2];
}

template <class T>
struct RewardInput {
  T command_vx, body_height;  // references
  T free_rise = 0;            // how far above body_height costs nothing (m)
  T forward_velocity;         // body frame
  // Height, vertical velocity and tilt count from the estimated ground.
  Vec3<T> velocity, position;  // world frame
  T upright;                   // w of the attitude relative to the ground
  Vec3<T> omega_body;
  const T* action;
  const T* previous_action;  // null in the first step of an episode
  int actions;
};

// Weighted sum of terms, each exp(-penalty) in [0, 1]:
//   0 forward speed   3 per m/s; body frame, against the user's command. The
//                     policy's own velocity residual is left out, or it could
//                     lower its target instead of tracking.
//   1 vertical speed  3 per m/s
//   2 height          20 per m: with 3, a sag of 4.6 cm would cost only 13 % of
//                     the term. The reference is the nominal height without the
//                     policy's height residual, or sagging would be free.
//   3 attitude        50 * (1 - w)
//   4 straight        5 per m and 3 per m/s sideways
//   5 rotation speed  squared
//   6 action change   squared. -penalty, not exp(-penalty): under PPO's
//                     exploration noise (std 0.30) exp() of a sum over 25
//                     actions averages 0.001 and gives no gradient.
//   7 gait speed      linear from the slowest gait up
//   8 action size     squared
template <class T>
struct Reward {
  T penalty[kRewardTerms], term[kRewardTerms], total;
};

template <class T>
ULA_HD Reward<T> locomotionReward(const RewardInput<T>& in) {
  Reward<T> r;
  T change = 0, size = 0;
  for (int i = 0; i < in.actions; ++i) {
    const T a = in.action[i];
    if (in.previous_action) {
      const T d = a - in.previous_action[i];
      change += d * d;
    }
    // The size counts the residuals: velocities, horizontal forces, footsteps and
    // height. Not the vertical forces, whose 0 is 125 N per leg and no neutral
    // value, nor the gait speed, where a slow gait is wanted and term 7 buys it
    // (a square around 0 would nearly cancel that), nor the swing height.
    const bool vertical_force = i >= 3 && i < 15 && (i - 3) % 3 == 2;
    if (i < kPhaseDeltaIndex && !vertical_force) size += a * a;
  }
  const T gait = in.actions > kPhaseDeltaIndex ? in.action[kPhaseDeltaIndex] + T(1)
                                               : T(0);
  const T upright = core::clampTo(in.upright, T(-1), T(1));

  r.penalty[0] = T(3) * std::fabs(in.forward_velocity - in.command_vx);
  r.penalty[1] = T(3) * std::fabs(in.velocity[2]);
  const T above = in.position[2] - in.body_height;
  r.penalty[2] = T(20) * (above < 0 ? -above : above < in.free_rise ? T(0) : above - in.free_rise);
  r.penalty[3] = T(50) * (T(1) - upright);
  r.penalty[4] = T(5) * std::fabs(in.position[1]) + T(3) * std::fabs(in.velocity[1]);
  r.penalty[5] = in.omega_body.squaredNorm();
  r.penalty[6] = change;
  r.penalty[7] = gait > 0 ? gait : T(0);
  r.penalty[8] = size;

  // The action change's 0.0025 is a coefficient, not the weight of an exp term:
  // legged_gym's action_rate (-0.01 against 1.0 for tracking), scaled to term 0.
  constexpr double kWeight[kRewardTerms] = {0.25,  0.10,   0.35, 0.15, 0.15,
                                            0.025, 0.0025, 0.05, 0.05};
  r.total = 0;
  for (int i = 0; i < kRewardTerms; ++i) {
    r.term[i] = i == 6 ? -r.penalty[i] : std::exp(-r.penalty[i]);
    r.total += T(kWeight[i]) * r.term[i];
  }
  return r;
}

// legged_gym's joint-limit penalty (dof_pos_limits) for the knees' lower limit: 1
// per rad that a knee is below the soft limit, the edge of the middle 90 % of its
// range.
template <class T>
ULA_HD T kneeLimitPenalty(T lower, T upper, const T knee[4]) {
  const T soft = lower + T(0.05) * (upper - lower);
  T below = 0;
  for (int leg = 0; leg < 4; ++leg) {
    if (knee[leg] < soft) below += soft - knee[leg];
  }
  return below;
}

// 0.01 per 10 cm that the policy lifts the feet above the lowest swing height, or
// it would step high all the time just in case. The bump reflex's lift is free.
template <class T>
ULA_HD T swingHeightCost(const T* action, int actions) {
  if (actions <= core::kSwingHeightIndex) return T(0);
  const int heights = actions >= core::kSwingCurveDim ? core::kLegs : 1;
  T sum = 0;
  for (int i = 0; i < heights; ++i) {
    sum += core::clampTo(action[core::kSwingHeightIndex + i], T(-1), T(1)) + T(1);
  }
  return T(0.01) * sum / T(heights);
}

template <class T>
ULA_HD bool hasFallen(const Vec3<T>& position, const Vec3<T>& rpy,
                      T trunk_contact_force) {
  const bool finite = std::isfinite(position[0]) && std::isfinite(position[1]) &&
                      std::isfinite(position[2]) && std::isfinite(rpy[0]) &&
                      std::isfinite(rpy[1]);
  return !finite || trunk_contact_force > T(kFallContactForceN) ||
         std::fabs(rpy[0]) > T(kFallRollRad) ||
         std::fabs(rpy[1]) > T(kFallPitchRad);
}

}  // namespace ula::env

#endif  // ULA_RL_ENV_WBC_REWARD_HH_
