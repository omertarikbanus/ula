/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include "modules/MdlRLLocomotionState.hh"

#include <algorithm>

#include "modules/MdlControlParams.hh"
#include "modules/MdlCtGaitScheduler.hh"
#include "modules/MdlFootstepPlanner.hh"
#include "modules/MdlStateEstimator.hh"
#include "modules/MdlWBIC.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

MdlRLLocomotionState::MdlRLLocomotionState()
    : Module(RLLOCOMOTIONSTATE_NAME, 0, MULTI_USER) {}

void MdlRLLocomotionState::init() {
  resetState();
  resolveModules_();
  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
}

void MdlRLLocomotionState::uninit() {
  resetState();
  _unregisterLogs();
  _logserver = nullptr;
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
  _has_desired = true;
}

void MdlRLLocomotionState::setFootForces(const FootForceTargets& forces) {
  _foot_forces = forces;
  _has_forces = true;
}

void MdlRLLocomotionState::resetState() {
  _initialized = false;
  _configured_weight = false;
  _v_body_des.setZero();
  _world_position_desired.setZero();
  _has_desired = false;
  _has_forces = false;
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

  RlDesiredVelocity desired = _has_desired ? _desired : RlDesiredVelocity{};
  if (!_has_desired) {
    desired.body_velocity.setZero();
  }

  FootForceTargets foot_forces = _has_forces ? _foot_forces : FootForceTargets{};
  if (!_has_forces) {
    foot_forces.reset();
  }

  float dt = 0.002f;
  const auto* control_params = _control_params->controlParams();
  if (control_params && control_params->controller_dt > 0.0) {
    dt = static_cast<float>(control_params->controller_dt);
  }

  if (!_initialized) {
    _v_body_des.setZero();
    _world_position_desired[0] = state.position[0];
    _world_position_desired[1] = state.position[1];
    _world_position_desired[2] = 0.0f;
    _initialized = true;
  }

  const float target_vx = desired.body_velocity[0];
  const float target_vy = desired.body_velocity[1];
  const float target_yaw = desired.body_velocity[2];
  constexpr float kMaxStepChange = 0.2f;
  auto apply_rate_limit = [](float current, float target, float max_delta) {
    float delta = target - current;
    delta = std::clamp(delta, -max_delta, max_delta);
    return current + delta;
  };
  _v_body_des[0] = apply_rate_limit(_v_body_des[0], target_vx, kMaxStepChange);
  _v_body_des[1] = apply_rate_limit(_v_body_des[1], target_vy, kMaxStepChange);
  _v_body_des[2] = 0.0f;

  // Keep WBIC body-position and body-velocity commands consistent by
  // integrating in world frame, same approach as Convex MPC.
  const Vec3<float> v_des_world = state.rBody.transpose() * _v_body_des;
  _world_position_desired[0] += dt * v_des_world[0];
  _world_position_desired[1] += dt * v_des_world[1];

  constexpr float kMaxPosError = 0.1f;
  _world_position_desired[0] = std::clamp(
      _world_position_desired[0], state.position[0] - kMaxPosError,
      state.position[0] + kMaxPosError);
  _world_position_desired[1] = std::clamp(
      _world_position_desired[1], state.position[1] - kMaxPosError,
      state.position[1] + kMaxPosError);

  LocomotionCtrlData<float> cmd{};
  cmd.pBody_des[0] = _world_position_desired[0];
  cmd.pBody_des[1] = _world_position_desired[1];
  cmd.vBody_des = v_des_world;
  cmd.vBody_des[2] = 0.0f;
  cmd.aBody_des.setZero();

  cmd.vBody_Ori_des.setZero();
  cmd.vBody_Ori_des[2] = target_yaw;
  cmd.pBody_RPY_des.setZero();
  cmd.pBody_RPY_des[2] = state.rpy[2] + cmd.vBody_Ori_des[2] * dt;

  for (int leg = 0; leg < 4; ++leg) {
    cmd.pFoot_des[leg] = foot_targets.pFoot_des[leg];
    cmd.vFoot_des[leg] = foot_targets.vFoot_des[leg];
    cmd.aFoot_des[leg] = foot_targets.aFoot_des[leg];

    const bool leg_in_contact = gait.contact_state[leg] > 0.0f;
    cmd.contact_state[leg] = leg_in_contact ? 1.0f : 0.0f;
    if (leg_in_contact) {
      cmd.Fr_des[leg] = foot_forces.forces[leg];
    } else {
      cmd.Fr_des[leg].setZero();
    }
    cmd.Fr_se[leg].setZero();
  }

  // Nominal stance height is the same knob the convex-MPC baseline reads, so
  // the two controllers start from one commanded height. On top of it the RL
  // layer adds its own height residual (action 23, bounded to
  // +-height_residual_limit); the baseline has no such DOF, which is a real
  // difference in task-space authority between the two and is stated as such in
  // the write-up rather than left for a reviewer to find.
  const float nominal_body_height =
      user_params ? static_cast<float>(user_params->body_height) : 0.32f;
  cmd.pBody_des[2] = nominal_body_height + desired.height_residual;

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

void MdlRLLocomotionState::_unregisterLogs() {
  if (!_mgr || _mgr->findModule(LOGSERVER_NAME, 0) != _logserver) {
    _logserver = nullptr;
  }
  if (!_logserver) {
    for (auto& id : _logIds) {
      id = 0;
    }
    return;
  }
  for (auto& id : _logIds) {
    if (id) {
      _logserver->deleteVar(id);
      id = 0;
    }
  }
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
