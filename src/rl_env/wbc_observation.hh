/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * What the policy sees, for the CPU and the GPU. See docs/environments.md.
 */

#ifndef ULA_RL_ENV_WBC_OBSERVATION_HH_
#define ULA_RL_ENV_WBC_OBSERVATION_HH_

#include <cmath>

#include "control/core/common.hh"
#include "control/core/force_observer.hh"
#include "control/core/messages.hh"

namespace ula::env {

constexpr int kBaseObservations = 54;

struct ObservationInput {
  float command_vx, ground_height, body_height;
  const quadruped::StateEstimate<float>* estimate;
  const quadruped::GaitSchedule* gait;
  const float *q, *qd;   // 12 each, as the leg controller read them
  bool contact[4];
  Vec3<float> foot[4];  // body frame
};

// Writes kBaseObservations numbers and returns the position after them.
template <class T>
ULA_HD T* writeBaseObservation(const ObservationInput& in, T* out) {
  const quadruped::StateEstimate<float>& e = *in.estimate;
  *out++ = T(in.command_vx);  // the user's command, the same one the reward tracks
  for (int i = 0; i < 3; ++i) *out++ = T(e.vBody[i]);
  for (int i = 0; i < 3; ++i) *out++ = T(e.omegaBody[i]);
  for (int i = 0; i < 3; ++i) *out++ = T(e.rpy[i]);
  for (int i = 0; i < 12; ++i) *out++ = T(in.q[i]);
  for (int i = 0; i < 12; ++i) *out++ = T(in.qd[i]);
  for (int leg = 0; leg < 4; ++leg) *out++ = in.contact[leg] ? T(1) : T(0);
  // All four legs: a backward push loads the rear pair.
  for (int leg = 0; leg < 4; ++leg) {
    for (int i = 0; i < 3; ++i) *out++ = T(in.foot[leg][i]);
  }
  T phase = 0;
  for (int leg = 0; leg < 4; ++leg) phase += T(in.gait->swing_phase[leg]);
  phase = core::clampTo(phase / T(4), T(0), T(1)) * T(6.28318530717958647692);
  *out++ = std::sin(phase);
  *out++ = std::cos(phase);
  // The reward penalises the difference of these two, so the policy sees both.
  *out++ = T(e.position[2] - in.ground_height);
  *out++ = T(in.body_height);
  return out;
}

// `count` world-frame forces, 3 numbers each, rotated into the body frame and
// limited to +-core::kForceClampN. A null pointer writes zeros. A number that is not
// finite stays as it is.
template <class T>
ULA_HD T* writeForces(const Mat3<float>& to_body, const float* world, int count,
                      T* out) {
  for (int k = 0; k < count; ++k) {
    Vec3<float> f = Vec3<float>::Zero();
    if (world) {
      f = to_body *
          Vec3<float>(world[3 * k], world[3 * k + 1], world[3 * k + 2]);
    }
    for (int i = 0; i < 3; ++i) {
      *out++ = T(std::isfinite(f[i]) ? core::clampTo(f[i], -core::kForceClampN,
                                                       core::kForceClampN)
                                     : f[i]);
    }
  }
  return out;
}

// The blocks after the base observation of v2 and v3, in this order. est_leg is
// there in v3 only. A block that is not selected is written as zeros.
enum ObsBlock {
  kEstFoot = 1,
  kEstBody = 2,
  kTorque = 4,
  kTrueFoot = 8,
  kEstLeg = 16
};

// Forces in the world frame (N), torques in motor order (N m). See
// docs/environments.md.
struct ForceReadings {
  const float *est_foot, *est_body, *torque, *true_foot, *est_leg;
};

template <class T>
ULA_HD T* writeForceBlocks(int blocks, bool leg_observations,
                           const Mat3<float>& to_body, const ForceReadings& in,
                           T* out) {
  out = writeForces(to_body, blocks & kEstFoot ? in.est_foot : nullptr, 4, out);
  out = writeForces(to_body, blocks & kEstBody ? in.est_body : nullptr, 1, out);
  for (int j = 0; j < 12; ++j) *out++ = blocks & kTorque ? T(in.torque[j]) : T(0);
  out = writeForces(to_body, blocks & kTrueFoot ? in.true_foot : nullptr, 4, out);
  if (leg_observations) {
    out = writeForces(to_body, blocks & kEstLeg ? in.est_leg : nullptr, 4, out);
  }
  return out;
}

// Source of the contact flags, inputs 34-37.
enum class ContactFlags { kSchedule, kNone, kTruth, kEstimate };

// A foot is in contact when the floor's world-z force on it exceeds this (N).
constexpr float kContactForceN = 1.0f;

// The estimated contact flag of a foot after a new vertical force, with
// hysteresis.
ULA_HD inline bool estimatedContact(bool before, float fz, float on, float off) {
  if (fz > on) return true;
  return fz < off ? false : before;
}

}  // namespace ula::env

#endif  // ULA_RL_ENV_WBC_OBSERVATION_HH_
