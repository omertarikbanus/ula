/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include "modules/MdlConvexMPC.hh"

#include <algorithm>

#include "modules/MdlControlParams.hh"
#include "modules/MdlDesiredState.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ClockHW.hh"
#include "rtcore/ModuleManager.hh"
#include "rtcore/LogMsg.hh"

namespace quadruped {

MdlConvexMPC::MdlConvexMPC() : Module(MPCMODULE_NAME, 0, MULTI_USER) {}

void MdlConvexMPC::init() {
  _clearOutput();
  _has_output = false;
  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
}

void MdlConvexMPC::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
  _convexMPC.reset();
}

void MdlConvexMPC::activate() {
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
  if (_mgr) {
    if (!_control_params_module) {
      _control_params_module = dynamic_cast<MdlControlParams*>(
          _mgr->findModule(CONTROL_PARAMS_NAME, 0));
    }
    if (!_leg_controller_module) {
      _leg_controller_module = dynamic_cast<MdlLegController*>(
          _mgr->findModule(LEGCONTROLLER_NAME, 0));
    }
  }
  if (_control_params_module) {
    _control_params_cache = *_control_params_module->controlParams();
    _user_params_cache = *_control_params_module->userParams();
    _ensureConvexMPC(_control_params_cache, _user_params_cache);
  }
  // Initialize MPC state ONCE when activated (not every update!)
  if (_convexMPC) {
    _convexMPC->initialize();
  }
}

void MdlConvexMPC::deactivate() {}

void MdlConvexMPC::update() {
  _health = HealthStatus{};
  _health.timestamp = _mgr ? _mgr->readTime() : 0.0;
  _has_output = false;

  if (_mgr) {
    if (!_control_params_module) {
      _control_params_module = dynamic_cast<MdlControlParams*>(
          _mgr->findModule(CONTROL_PARAMS_NAME, 0));
    }
    if (!_state_estimator) {
      _state_estimator = dynamic_cast<MdlStateEstimator*>(
          _mgr->findModule(STATEESTIMATOR_NAME, 0));
    }
    if (!_desired_state) {
      _desired_state = dynamic_cast<MdlDesiredState*>(
          _mgr->findModule(DESIREDSTATE_NAME, 0));
    }
    if (!_leg_controller_module) {
      _leg_controller_module = dynamic_cast<MdlLegController*>(
          _mgr->findModule(LEGCONTROLLER_NAME, 0));
    }
  }

  if (!_control_params_module) {
    _clearOutput();
    _updateLogBuffers(-1, false);
    return;
  }
  _control_params_cache = *_control_params_module->controlParams();
  _user_params_cache = *_control_params_module->userParams();

  const int mode = static_cast<int>(_control_params_cache.control_mode);

  _ensureConvexMPC(_control_params_cache, _user_params_cache);
  if (!_convexMPC) {
    _clearOutput();
    _updateLogBuffers(mode, false);
    return;
  }

  if (!_state_estimator || !_desired_state || !_leg_controller_module) {
    _clearOutput();
    _updateLogBuffers(mode, false);
    return;
  }

  DesiredCommand desired{};
  if (!_desired_state->getDesiredCommand(&desired)) {
    _clearOutput();
    _updateLogBuffers(mode, false);
    return;
  }
  StateEstimate<float> state = _state_estimator->getCheetahStateEstimate();

  auto* leg = _leg_controller_module->legController();
  auto* quad = _leg_controller_module->quadruped();
  if (!leg || !quad) {
    _clearOutput();
    _updateLogBuffers(mode, false);
    return;
  }

  // NOTE: initialize() is now called in activate(), not here!
  // Calling it every update() was resetting firstRun=true every cycle,
  // which broke trajectory tracking.
  _convexMPC->run(state, leg, quad, &_control_params_cache, &_user_params_cache,
                  &desired);
  _copyOutput();
  _has_output = true;
  _updateLogBuffers(mode, true);
  _health.ok = true;
}

void MdlConvexMPC::_ensureConvexMPC(
    const RobotControlParameters& control_params,
    MIT_UserParameters& user_params) {
  if (_convexMPC) return;

  float dt = static_cast<float>(CLOCK_TO_SEC(_mgr->getStepPeriod()));
  if (control_params.controller_dt > 0.0) {
    dt = static_cast<float>(control_params.controller_dt);
  }

  int iterations = static_cast<int>(27.0f / (1000.0f * dt));
  if (_leg_controller_module) {
    auto* quad = _leg_controller_module->quadruped();
    if (quad && quad->_robotType == RobotType::CHEETAH_3) {
      iterations = static_cast<int>(33.0f / (1000.0f * dt));
    }
  }
  iterations = std::max(1, iterations);

  _convexMPC = std::make_unique<ConvexMPCLocomotion>(
      dt, iterations, &user_params);
}

void MdlConvexMPC::_clearOutput() {
  _mpcOutput.pBody_des.setZero();
  _mpcOutput.vBody_des.setZero();
  _mpcOutput.aBody_des.setZero();
  _mpcOutput.pBody_RPY_des.setZero();
  _mpcOutput.vBody_Ori_des.setZero();
  for (int i = 0; i < 4; ++i) {
    _mpcOutput.pFoot_des[i].setZero();
    _mpcOutput.vFoot_des[i].setZero();
    _mpcOutput.aFoot_des[i].setZero();
    _mpcOutput.Fr_des[i].setZero();
    _mpcOutput.Fr_se[i].setZero();
    _mpcOutput.contact_state[i] = 0.0f;
  }
}

void MdlConvexMPC::_copyOutput() {
  _mpcOutput.pBody_des = _convexMPC->pBody_des;
  _mpcOutput.vBody_des = _convexMPC->vBody_des;
  _mpcOutput.aBody_des = _convexMPC->aBody_des;
  _mpcOutput.pBody_RPY_des = _convexMPC->pBody_RPY_des;
  _mpcOutput.vBody_Ori_des = _convexMPC->vBody_Ori_des;

  for (int i = 0; i < 4; ++i) {
    _mpcOutput.pFoot_des[i] = _convexMPC->pFoot_des[i];
    _mpcOutput.vFoot_des[i] = _convexMPC->vFoot_des[i];
    _mpcOutput.aFoot_des[i] = _convexMPC->aFoot_des[i];
    _mpcOutput.Fr_des[i] = _convexMPC->Fr_des[i];
    _mpcOutput.Fr_se[i].setZero();
    _mpcOutput.contact_state[i] = _convexMPC->contact_state[i] ;
  }
}

void MdlConvexMPC::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;

  const char* module_name = MPCMODULE_NAME;
  _logIds[0] = _logserver->registerVar(rtcore::LOG_INT, 1, module_name,
                                       "mpc_run",
                                       reinterpret_cast<unsigned char*>(&_log_run));
  _logIds[1] = _logserver->registerVar(rtcore::LOG_INT, 1, module_name,
                                       "mpc_control_mode",
                                       reinterpret_cast<unsigned char*>(&_log_control_mode));
  _logIds[2] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "mpc_body_pos_cmd",
                                       reinterpret_cast<unsigned char*>(_log_body_pos_cmd));
  _logIds[3] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "mpc_body_vel_cmd",
                                       reinterpret_cast<unsigned char*>(_log_body_vel_cmd));
  _logIds[4] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "mpc_body_acc_cmd",
                                       reinterpret_cast<unsigned char*>(_log_body_acc_cmd));
  _logIds[5] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "mpc_body_rpy_cmd",
                                       reinterpret_cast<unsigned char*>(_log_body_rpy_cmd));
  _logIds[6] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "mpc_body_ang_vel_cmd",
                                       reinterpret_cast<unsigned char*>(_log_body_avel_cmd));
  _logIds[7] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name,
                                       "mpc_foot_pos_cmd",
                                       reinterpret_cast<unsigned char*>(_log_foot_pos_cmd));
  _logIds[8] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name,
                                       "mpc_foot_vel_cmd",
                                       reinterpret_cast<unsigned char*>(_log_foot_vel_cmd));
  _logIds[9] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name,
                                       "mpc_foot_acc_cmd",
                                       reinterpret_cast<unsigned char*>(_log_foot_acc_cmd));
  _logIds[10] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name,
                                        "mpc_foot_final_pos",
                                        reinterpret_cast<unsigned char*>(_log_foot_final_pos));
  _logIds[11] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name,
                                        "mpc_Fr_des",
                                        reinterpret_cast<unsigned char*>(_log_fr_des));
  _logIds[12] = _logserver->registerVar(rtcore::LOG_FLOAT, 4, module_name,
                                        "mpc_contact",
                                        reinterpret_cast<unsigned char*>(_log_contact));
  _logIds[13] = _logserver->registerVar(
      rtcore::LOG_FLOAT, 1, module_name, "mpc_solve_ms",
      reinterpret_cast<unsigned char*>(&_log_solve_ms));
  _logIds[14] = _logserver->registerVar(
      rtcore::LOG_FLOAT, 1, module_name, "mpc_solution_age_ms",
      reinterpret_cast<unsigned char*>(&_log_solution_age_ms));
}

void MdlConvexMPC::_unregisterLogs() {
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

void MdlConvexMPC::_updateLogBuffers(int mode, bool ran_mpc) {
  _log_run = ran_mpc ? 1 : 0;
  _log_control_mode = mode;

  _log_body_pos_cmd[0] = _mpcOutput.pBody_des[0];
  _log_body_pos_cmd[1] = _mpcOutput.pBody_des[1];
  _log_body_pos_cmd[2] = _mpcOutput.pBody_des[2];

  _log_body_vel_cmd[0] = _mpcOutput.vBody_des[0];
  _log_body_vel_cmd[1] = _mpcOutput.vBody_des[1];
  _log_body_vel_cmd[2] = _mpcOutput.vBody_des[2];

  _log_body_acc_cmd[0] = _mpcOutput.aBody_des[0];
  _log_body_acc_cmd[1] = _mpcOutput.aBody_des[1];
  _log_body_acc_cmd[2] = _mpcOutput.aBody_des[2];

  _log_body_rpy_cmd[0] = _mpcOutput.pBody_RPY_des[0];
  _log_body_rpy_cmd[1] = _mpcOutput.pBody_RPY_des[1];
  _log_body_rpy_cmd[2] = _mpcOutput.pBody_RPY_des[2];

  _log_body_avel_cmd[0] = _mpcOutput.vBody_Ori_des[0];
  _log_body_avel_cmd[1] = _mpcOutput.vBody_Ori_des[1];
  _log_body_avel_cmd[2] = _mpcOutput.vBody_Ori_des[2];

  for (int leg = 0; leg < 4; ++leg) {
    _log_contact[leg] = _mpcOutput.contact_state[leg];
    for (int i = 0; i < 3; ++i) {
      const int idx = leg * 3 + i;
      _log_foot_pos_cmd[idx] = _mpcOutput.pFoot_des[leg][i];
      _log_foot_vel_cmd[idx] = _mpcOutput.vFoot_des[leg][i];
      _log_foot_acc_cmd[idx] = _mpcOutput.aFoot_des[leg][i];
      _log_foot_final_pos[idx] =
          _convexMPC ? _convexMPC->pFoot_final[leg][i] : 0.0f;
      _log_fr_des[idx] = _mpcOutput.Fr_des[leg][i];
    }
  }

  // Dense-solve diagnostics (async mode: measured inside the worker).
  _log_solve_ms = _convexMPC ? _convexMPC->lastDenseSolveMs() : 0.0f;
  _log_solution_age_ms =
      _convexMPC ? _convexMPC->denseSolutionAgeMs() : 0.0f;
}

}  // namespace quadruped
