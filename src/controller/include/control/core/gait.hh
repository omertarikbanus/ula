/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * The gait clock: which feet are down and how far each leg is through its
 * stance or swing.
 */

#ifndef ULA_CONTROL_CORE_GAIT_HH
#define ULA_CONTROL_CORE_GAIT_HH

#include <cmath>

#include "control/core/common.hh"
#include "control/core/messages.hh"

namespace ula::core {

using quadruped::GaitSchedule;

constexpr float kDefaultPhaseDelta = 1.0f / 200.0f;  // of a cycle per tick
constexpr float kMaxPhaseDelta = 2.0f * kDefaultPhaseDelta;

// Per leg, as shares of the cycle.
struct GaitConfig {
  float phase_offset[4], contact_duration[4];
};

struct GaitState {
  float cycle_time, time_into_cycle, theta;
};

ULA_HD inline float wrapUnitInterval(float value) {
  float wrapped = std::fmod(value, 1.0f);
  if (wrapped < 0.0f) {
    wrapped += 1.0f;
  }
  return wrapped;
}

ULA_HD inline void resetGait(GaitState& state, float dt) {
  const float cycle = dt * 40.0f;
  state.cycle_time = cycle < 1e-4f ? 1e-4f : cycle;
  state.time_into_cycle = 0.0f;
  state.theta = 0.0f;
}

// One control tick. dt is the control period (s).
ULA_HD inline GaitSchedule stepGait(const GaitConfig& config, GaitState& state,
                                    float phase_delta, float dt) {
  const float delta_theta = clampTo(phase_delta, 0.0f, kMaxPhaseDelta);
  const float step = dt < 1e-6f ? 1e-6f : dt;
  const float safe_delta = delta_theta < 1e-5f ? 1e-5f : delta_theta;

  const float inst_cycle = clampTo(step / safe_delta, 0.02f, 2.0f);
  constexpr float kAlpha = 0.1f;
  state.cycle_time = (1.0f - kAlpha) * state.cycle_time + kAlpha * inst_cycle;

  const float prev_theta = state.theta;
  state.theta = wrapUnitInterval(state.theta + delta_theta);

  state.time_into_cycle += step;
  if (state.theta < prev_theta) {
    const float measured = clampTo(state.time_into_cycle, 0.02f, 2.0f);
    constexpr float kBeta = 0.5f;
    state.cycle_time = (1.0f - kBeta) * state.cycle_time + kBeta * measured;
    state.time_into_cycle = 0.0f;
  }

  GaitSchedule schedule{};
  for (int leg = 0; leg < kLegs; ++leg) {
    const float offset = wrapUnitInterval(config.phase_offset[leg]);
    const float duration = clampTo(config.contact_duration[leg], 0.0f, 1.0f);
    const float swing_duration = 1.0f - duration;

    float contact_state = 0.0f;
    float contact_progress = 0.0f;
    if (duration > 1e-5f) {
      const float shifted = wrapUnitInterval(state.theta - offset);
      if (shifted < duration) {
        contact_progress = shifted / duration;
        contact_state = 1.0f;
      }
    }

    float swing_progress = 0.0f;
    if (swing_duration > 1e-5f) {
      const float swing_offset = wrapUnitInterval(offset + duration);
      const float shifted = wrapUnitInterval(state.theta - swing_offset);
      if (shifted < swing_duration) {
        swing_progress = shifted / swing_duration;
      }
    }

    schedule.contact_state[leg] = contact_state;
    schedule.contact_phase[leg] = contact_progress;
    schedule.swing_phase[leg] = swing_progress;
    schedule.stance_duration[leg] = duration * state.cycle_time;
    schedule.swing_duration[leg] = swing_duration * state.cycle_time;
  }
  schedule.gait_phase = state.theta;
  schedule.delta_theta = delta_theta;
  return schedule;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_GAIT_HH
