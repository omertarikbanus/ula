/* 
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 * 
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
*/

#include "supervisor/SupervisorStates.hh"

#include <algorithm>
#include <cmath>
#include <iostream>

#include "math/orientation_tools.h"
#include "modules/MdlControlParams.hh"
#include "modules/MdlConvexMPC.hh"
#include "modules/MdlDesiredState.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlStateEstimator.hh"
#include "modules/MdlStandUp.hh"
#include "modules/MdlWBIC.hh"
namespace quadruped {
namespace {
float estimateTotalMass(Quadruped<float>& quad) {
  const float leg_mass =
      static_cast<float>(quad._abadInertia.getMass() +
                         quad._hipInertia.getMass() +
                         quad._kneeInertia.getMass());
  return quad._bodyMass + 4.0f * leg_mass;
}
}  // namespace

void SupervisorState::setModules(MdlControlParams* control_params,
                                 MdlDesiredState* desired_state,
                                 MdlStateEstimator* state_estimator,
                                 MdlLegController* leg_controller,
                                 MdlConvexMPC* convex_mpc, MdlWBIC* wbic,
                                 MdlStandUp* standup) {
  _control_params_module = control_params;
  _desired_state_module = desired_state;
  _state_estimator_module = state_estimator;
  _leg_controller_module = leg_controller;
  _convex_mpc_module = convex_mpc;
  _wbic_module = wbic;
  _standup_module = standup;
}

void SupervisorState::setTiming(double time, bool auto_transitions,
                                double auto_standup_time,
                                double auto_balance_time,
                                double auto_locomotion_time) {
  _time = time;
  _auto_transitions = auto_transitions;
  _auto_standup_time = auto_standup_time;
  _auto_balance_time = auto_balance_time;
  _auto_locomotion_time = auto_locomotion_time;
}

void SupervisorState::refreshInputs() {
  _has_control_params = false;
  _has_user_params = false;
  _has_desired = false;
  _has_state = false;
  _control_mode = ControlMode::kInvalid;

  if (_control_params_module) {
    _control_params = *_control_params_module->controlParams();
    _user_params = *_control_params_module->userParams();
    _has_control_params = true;
    _has_user_params = true;
    _control_mode = toControlMode(_control_params.control_mode);
  }

  if (_desired_state_module) {
    _has_desired = _desired_state_module->getDesiredCommand(&_desired);
  }

  if (_state_estimator_module) {
    _state_est = _state_estimator_module->getCheetahStateEstimate();
    _has_state = true;
  }

  _leg_controller =
      _leg_controller_module ? _leg_controller_module->legController()
                             : nullptr;
  _quadruped =
      _leg_controller_module ? _leg_controller_module->quadruped() : nullptr;
}

SupervisorStateName SupervisorState::modeToState(ControlMode mode) {
  switch (mode) {
    case ControlMode::kPassive:
      return SupervisorStateName::PASSIVE;
    case ControlMode::kStandUp:
      return SupervisorStateName::STAND_UP;
    case ControlMode::kBalanceStand:
      return SupervisorStateName::BALANCE_STAND;
    case ControlMode::kLocomotion:
      return SupervisorStateName::LOCOMOTION;
    case ControlMode::kRlLocomotion:
      return SupervisorStateName::RL_LOCOMOTION;
    default:
      return SupervisorStateName::PASSIVE;
  }
}

ControlMode SupervisorState::stateToMode(SupervisorStateName name) {
  switch (name) {
    case SupervisorStateName::PASSIVE:
      return ControlMode::kPassive;
    case SupervisorStateName::STAND_UP:
      return ControlMode::kStandUp;
    case SupervisorStateName::BALANCE_STAND:
      return ControlMode::kBalanceStand;
    case SupervisorStateName::LOCOMOTION:
      return ControlMode::kLocomotion;
    case SupervisorStateName::RL_LOCOMOTION:
      return ControlMode::kRlLocomotion;
    default:
      return ControlMode::kInvalid;
  }
}

float SupervisorState::floatingBaseWeight_() const {
  if (_has_user_params) {
    return static_cast<float>(_user_params.floating_base_weight);
  }
  return static_cast<float>(MIT_UserParameters().floating_base_weight);
}

void PassiveState::onEnter() {
  if (_state_estimator_module) {
    _state_estimator_module->clearContactOverride();
  }
  if (_wbic_module) {
    _wbic_module->clearCommand();
  }
}

SupervisorStateName PassiveState::checkTransition() {
  if (_auto_transitions && _time >= _auto_standup_time) {
    return SupervisorStateName::STAND_UP;
  }
  return SupervisorState::checkTransition();
}

void StandUpState::onEnter() {
  if (_state_estimator_module) {
    _state_estimator_module->clearContactOverride();
  }
  if (_wbic_module) {
    _wbic_module->clearCommand();
  }
}

SupervisorStateName StandUpState::checkTransition() {
  if (_auto_transitions && _time >= _auto_balance_time) {
    return SupervisorStateName::BALANCE_STAND;
  }
  return SupervisorState::checkTransition();
}

void BalanceStandState::onEnter() {
  _resetState();
  if (_wbic_module) {
    _wbic_module->setFloatingBaseWeight(10000.0f);
    _wbic_module->clearCommand();
  }
}

void BalanceStandState::run() {
  if (!_has_state || !_quadruped || !_wbic_module) {
    if (_wbic_module) {
      _wbic_module->clearCommand();
    }
    return;
  }

  if (!_balance_initialized) {
    _resetState();
  }

  if (_state_estimator_module) {
    Vec4<float> contactState;
    contactState << 0.5f, 0.5f, 0.5f, 0.5f;
    _state_estimator_module->setContactOverride(contactState);
  }

  LocomotionCtrlData<float> cmd{};
  cmd.pBody_des.setZero();
  cmd.vBody_des.setZero();
  cmd.aBody_des.setZero();
  cmd.pBody_RPY_des.setZero();
  cmd.vBody_Ori_des.setZero();
  cmd.contact_state.setZero();
  for (size_t i = 0; i < 4; ++i) {
    cmd.pFoot_des[i].setZero();
    cmd.vFoot_des[i].setZero();
    cmd.aFoot_des[i].setZero();
    cmd.Fr_des[i].setZero();
    cmd.Fr_se[i].setZero();
  }
  cmd.pBody_des = _ini_body_pos;
  cmd.vBody_des.setZero();
  cmd.aBody_des.setZero();
  cmd.pBody_RPY_des = _ini_body_ori_rpy;
  cmd.vBody_Ori_des.setZero();

  if (_has_control_params && _has_desired) {
    if (_control_params.use_rc) {
      const rc_control_settings& rc_cmd = _desired.rc;
      cmd.pBody_RPY_des[0] = rc_cmd.rpy_des[0] * 1.4f;
      cmd.pBody_RPY_des[1] = rc_cmd.rpy_des[1] * 0.46f;
      cmd.pBody_RPY_des[2] -= rc_cmd.rpy_des[2];
      cmd.pBody_des[2] += 0.12f * static_cast<float>(rc_cmd.height_variation);
    } else {
      cmd.pBody_RPY_des[0] =
          0.6f * _desired.gamepad.leftStickAnalog[0];
      cmd.pBody_RPY_des[1] =
          0.6f * _desired.gamepad.rightStickAnalog[0];
      cmd.pBody_RPY_des[2] -= _desired.gamepad.rightStickAnalog[1];
      cmd.pBody_des[2] += 0.12f * _desired.gamepad.rightStickAnalog[0];
    }
  }

  for (size_t i = 0; i < 4; ++i) {
    cmd.pFoot_des[i].setZero();
    cmd.vFoot_des[i].setZero();
    cmd.aFoot_des[i].setZero();
    cmd.Fr_des[i].setZero();
    cmd.Fr_des[i][2] = _body_weight / 4.0f;
    cmd.contact_state[i] = 1.0f;
  }

  if (_has_desired && _desired.trigger_pressed) {
    cmd.pBody_des[2] = 0.05f;
    if (_last_height_command - cmd.pBody_des[2] > 0.001f) {
      cmd.pBody_des[2] = _last_height_command - 0.001f;
    }
  }
  _last_height_command = cmd.pBody_des[2];

  _wbic_module->setCommand(cmd);
}

SupervisorStateName BalanceStandState::checkTransition() {
  if (_auto_transitions && _time >= _auto_locomotion_time) {
    return SupervisorStateName::LOCOMOTION;
  }
  return SupervisorState::checkTransition();
}

void BalanceStandState::onExit() {
  _balance_initialized = false;
}

void BalanceStandState::_resetState() {
  if (!_has_state || !_quadruped) return;

  _ini_body_pos = _state_est.position;
  if (_ini_body_pos[2] < 0.2f) {
    _ini_body_pos[2] = 0.3f;
  }
  _last_height_command = _ini_body_pos[2];
  _ini_body_ori_rpy = _state_est.rpy;
  _body_weight = estimateTotalMass(*_quadruped) * 9.81f;
  _balance_initialized = true;
}

void LocomotionState::onEnter() {
  if (_wbic_module) {
    _wbic_module->setFloatingBaseWeight(floatingBaseWeight_());
    _wbic_module->clearCommand();
  }
  resetMpcCache_();
}

void LocomotionState::run() {
  if (!_has_state || !_leg_controller || !_quadruped || !_wbic_module) {
    if (_wbic_module) {
      _wbic_module->clearCommand();
    }
    if (_state_estimator_module) {
      _state_estimator_module->clearContactOverride();
    }
    return;
  }

  constexpr double kMpcHoldSec = 0.05;
  LocomotionCtrlData<float> mpc{};
  bool have_mpc = false;
  if (_convex_mpc_module && _convex_mpc_module->hasOutput()) {
    mpc = _convex_mpc_module->output();
    _last_mpc_cmd = mpc;
    _last_mpc_time = _time;
    _have_mpc_cmd = true;
    have_mpc = true;
  } else if (_have_mpc_cmd && (_time - _last_mpc_time) <= kMpcHoldSec) {
    mpc = _last_mpc_cmd;
    have_mpc = true;
  }

  if (!have_mpc) {
    _wbic_module->clearCommand();
    if (_state_estimator_module) {
      _state_estimator_module->clearContactOverride();
    }
    return;
  }
  if (!_has_user_params || _user_params.use_wbc <= 0.9f) {
    _wbic_module->clearCommand();
    if (_state_estimator_module) {
      _state_estimator_module->clearContactOverride();
    }
    return;
  }

  if (_state_estimator_module) {
    _state_estimator_module->setContactOverride(mpc.contact_state);
  }

  _wbic_module->setCommand(mpc);
}

SupervisorStateName LocomotionState::checkTransition() {
  if (!locomotionSafe()) {
    return SupervisorStateName::BALANCE_STAND;
  }
  return SupervisorState::checkTransition();
}

bool LocomotionState::locomotionSafe() const {
  return true;
  if (!_has_state || !_leg_controller) return false;

  const auto& seResult = _state_est;
  const float max_roll = 40.0f;
  const float max_pitch = 40.0f;

  if (std::fabs(seResult.rpy[0]) > ::ori::deg2rad(max_roll)) {
    printf("Unsafe locomotion: roll is %.3f degrees (max %.3f)\n",
           ::ori::rad2deg(seResult.rpy[0]), max_roll);
    return false;
  }

  if (std::fabs(seResult.rpy[1]) > ::ori::deg2rad(max_pitch)) {
    printf("Unsafe locomotion: pitch is %.3f degrees (max %.3f)\n",
           ::ori::rad2deg(seResult.rpy[1]), max_pitch);
    return false;
  }

  for (int leg = 0; leg < 4; leg++) {
    auto p_leg = _leg_controller->datas[leg].p;
    if (p_leg[2] > 0) {
      printf("Unsafe locomotion: leg %d is above hip (%.3f m)\n", leg, p_leg[2]);
      return false;
    }

    if (std::fabs(p_leg[1] > 0.18)) {
      printf("Unsafe locomotion: leg %d's y-position is bad (%.3f m)\n", leg,
             p_leg[1]);
      return false;
    }

    auto v_leg = _leg_controller->datas[leg].v.norm();
    if (std::fabs(v_leg) > 9.) {
      printf("Unsafe locomotion: leg %d is moving too quickly (%.3f m/s)\n", leg,
             v_leg);
      return false;
    }
  }

  return true;
}

void LocomotionState::resetMpcCache_() {
  _have_mpc_cmd = false;
  _last_mpc_time = 0.0;
  _last_mpc_cmd.setZero();
}

void RLLocomotionState::onEnter() {
  if (_wbic_module) {
    _wbic_module->setFloatingBaseWeight(floatingBaseWeight_());
    _wbic_module->clearCommand();
  }
  _initialized = false;
  _v_body_des.setZero();
}

void RLLocomotionState::run() {
  if (!_has_state || !_wbic_module) {
    if (_wbic_module) {
      _wbic_module->clearCommand();
    }
    return;
  }

  // RLLocomotion control is handled by MdlRLLocomotionState module in RL builds.
  _wbic_module->clearCommand();
}

SupervisorStateName RLLocomotionState::checkTransition() {
  return SupervisorState::checkTransition();
}

}  // namespace quadruped
