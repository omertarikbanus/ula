/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlCtGaitScheduler.hh"

#include "modules/MdlControlParams.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

namespace {

// Trot: offsets and contact durations of FR, FL, HR, HL.
constexpr ula::core::GaitConfig kTrot{{0.0f, 0.5f, 0.5f, 0.0f},
                                      {0.5f, 0.5f, 0.5f, 0.5f}};
// The control period the gait is reset with, before the parameters are read.
constexpr float kResetDt = 0.002f;

}  // namespace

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

  const GaitSchedule schedule = ula::core::stepGait(
      kTrot, state_, _phase_delta_input, control_dt_);

  _last_schedule = schedule;
  _has_schedule = true;

  Vec4<float> contact_phase;
  for (int leg = 0; leg < ula::core::kLegs; ++leg) {
    contact_phase[leg] = schedule.contact_state[leg];
  }
  _contact_phase_vec = contact_phase;
  if (_state_estimator) {
    _state_estimator->setContactOverride(contact_phase);
  }
}

void MdlCtGaitScheduler::setPhaseDelta(float delta) {
  _phase_delta_input = delta;
}

void MdlCtGaitScheduler::reset_() {
  control_dt_ = kResetDt;
  ula::core::resetGait(state_, control_dt_);
  _phase_delta_input = ula::core::kDefaultPhaseDelta;
  _has_schedule = false;
  _last_schedule = GaitSchedule{};
  _contact_phase_vec.setZero();
}

}  // namespace quadruped
