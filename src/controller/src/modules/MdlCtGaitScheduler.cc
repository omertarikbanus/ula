/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include "modules/MdlCtGaitScheduler.hh"

#include <algorithm>
#include <cmath>

#include "modules/MdlControlParams.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

MdlCtGaitScheduler::MdlCtGaitScheduler()
    : Module(CTGAITSCHEDULER_NAME, 0, MULTI_USER) {
  reset_();
}

void MdlCtGaitScheduler::init() {
  reset_();
}

void MdlCtGaitScheduler::uninit() {}

void MdlCtGaitScheduler::activate() {
  reset_();
}

void MdlCtGaitScheduler::deactivate() {}

void MdlCtGaitScheduler::update() {
  if (!_control_params && _mgr) {
    _control_params = dynamic_cast<MdlControlParams*>(
        _mgr->findModule(CONTROL_PARAMS_NAME, 0));
  }
  if (!_state_estimator && _mgr) {
    _state_estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
  if (_control_params) {
    const auto* control_params = _control_params->controlParams();
    if (control_params && control_params->controller_dt > 0.0) {
      control_dt_ = static_cast<float>(control_params->controller_dt);
    }
  }

  float delta_theta = kDefaultPhaseDelta;
  if (_has_phase_delta) {
    delta_theta = _phase_delta_input;
  }
  delta_theta = std::clamp(delta_theta, 0.0f, kMaxPhaseDelta);

  const float dt = std::max(control_dt_, 1e-6f);
  const float safe_delta = std::max(delta_theta, 1e-5f);

  const float inst_cycle = std::clamp(dt / safe_delta, 0.02f, 2.0f);
  constexpr float kAlpha = 0.1f;
  cycle_time_seconds_ =
      (1.0f - kAlpha) * cycle_time_seconds_ + kAlpha * inst_cycle;

  const float prev_theta = theta_;
  theta_ = wrapUnitInterval_(theta_ + delta_theta);

  time_into_cycle_ += dt;
  if (theta_ < prev_theta) {
    const float measured = std::clamp(time_into_cycle_, 0.02f, 2.0f);
    constexpr float kBeta = 0.5f;
    cycle_time_seconds_ =
        (1.0f - kBeta) * cycle_time_seconds_ + kBeta * measured;
    time_into_cycle_ = 0.0f;
  }

  updateStates_();

  GaitSchedule schedule{};
  schedule.contact_state = contact_state_;
  schedule.contact_phase = contact_phase_;
  schedule.swing_phase = swing_phase_;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    schedule.stance_duration[leg] =
        contact_durations_[leg] * cycle_time_seconds_;
    schedule.swing_duration[leg] =
        swing_durations_[leg] * cycle_time_seconds_;
  }
  schedule.gait_phase = theta_;
  schedule.gait_cycle_time = cycle_time_seconds_;
  schedule.delta_theta = delta_theta;

  _last_schedule = schedule;
  _has_schedule = true;

  Vec4<float> contact_phase;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    contact_phase[leg] = contact_state_[leg];
  }
  _contact_phase_vec = contact_phase;
  if (_state_estimator) {
    _state_estimator->setContactOverride(contact_phase);
  }
}

void MdlCtGaitScheduler::setPhaseDelta(float delta) {
  _phase_delta_input = delta;
  _has_phase_delta = true;
}

float MdlCtGaitScheduler::wrapUnitInterval_(float value) {
  float wrapped = std::fmod(value, 1.0f);
  if (wrapped < 0.0f) {
    wrapped += 1.0f;
  }
  return wrapped;
}

void MdlCtGaitScheduler::updateStates_() {
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const float duration = contact_durations_[leg];
    float contact_progress = 0.0f;
    if (duration > 1e-5f) {
      const float shifted = wrapUnitInterval_(theta_ - phase_offsets_[leg]);
      if (shifted < duration) {
        contact_progress = shifted / duration;
      }
      contact_state_[leg] = (shifted < duration) ? 1.0f : 0.0f;
    } else {
      contact_state_[leg] = 0.0f;
    }
    contact_phase_[leg] = contact_progress;

    const float swing_duration = swing_durations_[leg];
    const float swing_offset =
        wrapUnitInterval_(phase_offsets_[leg] + contact_durations_[leg]);
    float swing_progress = 0.0f;
    if (swing_duration > 1e-5f) {
      const float shifted = wrapUnitInterval_(theta_ - swing_offset);
      if (shifted < swing_duration) {
        swing_progress = shifted / swing_duration;
      }
    }
    swing_phase_[leg] = swing_progress;
  }
}

void MdlCtGaitScheduler::reset_() {
  cycle_time_seconds_ = std::max(control_dt_ * 40.0f, 1e-4f);
  time_into_cycle_ = 0.0f;
  theta_ = 0.0f;
  _has_schedule = false;
  _has_phase_delta = false;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    phase_offsets_[leg] = wrapUnitInterval_(phase_offsets_[leg]);
    contact_durations_[leg] = std::clamp(contact_durations_[leg], 0.0f, 1.0f);
    swing_durations_[leg] = 1.0f - contact_durations_[leg];
  }
  updateStates_();
}

}  // namespace quadruped
