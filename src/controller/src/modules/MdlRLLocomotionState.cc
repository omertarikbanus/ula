/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlRLLocomotionState.hh"

#include <iterator>

#include "modules/MdlControlParams.hh"
#include "modules/MdlCtGaitScheduler.hh"
#include "modules/MdlFootstepPlanner.hh"
#include "modules/MdlStateEstimator.hh"
#include "modules/MdlWBIC.hh"
#include "core/LogVars.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

MdlRLLocomotionState::MdlRLLocomotionState()
    : Module(RLLOCOMOTIONSTATE_NAME, 0, MULTI_USER) {
  resetState();
}

void MdlRLLocomotionState::init() {
  resetState();
  resolveModules_();
  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
}

void MdlRLLocomotionState::uninit() {
  resetState();
  unregisterLogVars(_mgr, _logserver, _logIds, std::size(_logIds));
}

void MdlRLLocomotionState::activate() {
  resetState();
  resolveModules_();
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
}

void MdlRLLocomotionState::deactivate() {
  resetState();
}

void MdlRLLocomotionState::setDesiredVelocity(
    const RlDesiredVelocity& desired) {
  _desired = desired;
}

void MdlRLLocomotionState::setFootForces(const FootForceTargets& forces) {
  _foot_forces = forces;
}

void MdlRLLocomotionState::resetState() {
  _configured_weight = false;
  _body_state = ula::core::BodyTargetState{};
  _desired = RlDesiredVelocity{};
  _foot_forces.reset();
}

void MdlRLLocomotionState::update() {
  resolveModules_();
  if (!_control_params || !_gait_scheduler || !_footstep_planner ||
      !_state_estimator || !_wbic) {
    if (_wbic) {
      _wbic->clearCommand();
    }
    return;
  }

  const auto* user_params = _control_params->userParams();
  if (user_params && user_params->use_wbc <= 0.9f) {
    _wbic->clearCommand();
    return;
  }

  if (!_configured_weight) {
    _wbic->setFloatingBaseWeight(loadFloatingBaseWeight_());
    _configured_weight = true;
  }

  if (!_gait_scheduler->hasSchedule() ||
      !_footstep_planner->hasFootstepTargets()) {
    _wbic->clearCommand();
    return;
  }

  const auto& state = _state_estimator->getCheetahStateEstimate();
  const auto& gait = _gait_scheduler->gaitSchedule();
  const auto& foot_targets = _footstep_planner->footstepTargets();

  float dt = 0.002f;
  const auto* control_params = _control_params->controlParams();
  if (control_params && control_params->controller_dt > 0.0) {
    dt = static_cast<float>(control_params->controller_dt);
  }

  // The convex-MPC baseline reads the same nominal height.
  const float nominal_body_height =
      user_params ? static_cast<float>(user_params->body_height) : 0.32f;

  const LocomotionCtrlData<float> cmd = ula::core::bodyTargets(
      _body_state, state, gait, foot_targets, _desired, _foot_forces,
      nominal_body_height, dt);

  _log_body_pos_cmd[0] = cmd.pBody_des[0];
  _log_body_pos_cmd[1] = cmd.pBody_des[1];
  _log_body_pos_cmd[2] = cmd.pBody_des[2];
  _log_body_rpy_cmd[0] = cmd.pBody_RPY_des[0];
  _log_body_rpy_cmd[1] = cmd.pBody_RPY_des[1];
  _log_body_rpy_cmd[2] = cmd.pBody_RPY_des[2];

  _wbic->setCommand(cmd);
}

float MdlRLLocomotionState::loadFloatingBaseWeight_() {
  const auto* user_params = _control_params ? _control_params->userParams()
                                            : nullptr;
  if (user_params) {
    _floating_base_weight =
        static_cast<float>(user_params->floating_base_weight);
  }
  if (!_mgr) return _floating_base_weight;
  rtcore::ConfigTable cfg;
  if (!_mgr->getConfigTable("rl_command_source", cfg)) {
    return _floating_base_weight;
  }
  // An explicit [rl_command_source] entry still wins -- this parameter is
  // separable, so a training run may deliberately differ.
  _floating_base_weight = static_cast<float>(
      cfg.getDouble("floating_base_weight", _floating_base_weight));
  return _floating_base_weight;
}

void MdlRLLocomotionState::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;

  const char* module_name = RLLOCOMOTIONSTATE_NAME;
  _logIds[0] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "rl_body_pos_cmd",
                                       reinterpret_cast<unsigned char*>(_log_body_pos_cmd));
  _logIds[1] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "rl_body_rpy_cmd",
                                       reinterpret_cast<unsigned char*>(_log_body_rpy_cmd));
}

void MdlRLLocomotionState::resolveModules_() {
  if (!_mgr) return;
  if (!_control_params) {
    _control_params = dynamic_cast<MdlControlParams*>(
        _mgr->findModule(CONTROL_PARAMS_NAME, 0));
  }
  if (!_gait_scheduler) {
    _gait_scheduler = dynamic_cast<MdlCtGaitScheduler*>(
        _mgr->findModule(CTGAITSCHEDULER_NAME, 0));
  }
  if (!_footstep_planner) {
    _footstep_planner = dynamic_cast<MdlFootstepPlanner*>(
        _mgr->findModule(FOOTSTEPPLANNER_NAME, 0));
  }
  if (!_state_estimator) {
    _state_estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
  if (!_wbic) {
    _wbic = dynamic_cast<MdlWBIC*>(_mgr->findModule(WBICMODULE_NAME, 0));
  }
}

}  // namespace quadruped
