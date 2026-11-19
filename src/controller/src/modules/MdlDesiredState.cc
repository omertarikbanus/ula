/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include "modules/MdlDesiredState.hh"

#include <cstring>

#include "modules/MdlControlParams.hh"
#include "modules/MdlOperatorInput.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ClockHW.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"
#include "rtcore/LogMsg.hh"

namespace quadruped {

MdlDesiredState::MdlDesiredState()
    : Module(DESIREDSTATE_NAME, 0, MULTI_USER) {}

void MdlDesiredState::init() {
  _gamepad.zero();
  _resetRc();
  _loadConfig();
  _resolveModules();
  if (_control_params_module) {
    _control_params_cache = *_control_params_module->controlParams();
  }
  if (_state_estimator) {
    _state_estimate_cache = _state_estimator->getCheetahStateEstimate();
  }
  _ensureDesiredCommand();

  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
}

void MdlDesiredState::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
  _desiredStateCmd.reset();
}

void MdlDesiredState::activate() {
  _loadConfig();
  _resolveModules();
  if (_control_params_module) {
    _control_params_cache = *_control_params_module->controlParams();
  }
  if (_state_estimator) {
    _state_estimate_cache = _state_estimator->getCheetahStateEstimate();
  }
  _ensureDesiredCommand();
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
}

void MdlDesiredState::deactivate() {}

void MdlDesiredState::update() {
  _resolveModules();
  if (_control_params_module) {
    _control_params_cache = *_control_params_module->controlParams();
  }
  if (_state_estimator) {
    _state_estimate_cache = _state_estimator->getCheetahStateEstimate();
  }
  // The operator snapshot replaces the configured/RC gamepad only when its
  // explicit profile is enabled.  Invalid/stale/disconnected levels zero the
  // motion command; there is no fallback to the config-seeded sticks.
  if (_operator_input && _operator_input->enabled()) {
    if (_operator_input->motionAllowed()) {
      const auto& sample = _operator_input->sample();
      _gamepad.leftStickAnalog[0] = sample.lx;
      _gamepad.leftStickAnalog[1] = sample.ly;
      _gamepad.rightStickAnalog[0] = sample.rx;
      _gamepad.rightStickAnalog[1] = sample.ry;
      _gamepad.leftTriggerAnalog = sample.l2;
      _gamepad.rightTriggerAnalog = sample.r2;
      _gamepad.a = false;  // A is the arm edge, not a height trigger
    } else {
      _gamepad.zero();
    }
  }
  if (_desiredStateCmd) {
    _desiredStateCmd->convertToStateCommands();
  }
  DesiredCommand cmd{};
  cmd.reset();
  cmd.gamepad = _gamepad;
  cmd.rc = _rcCommand;
  if (_desiredStateCmd) {
    cmd.leftAnalog = _desiredStateCmd->leftAnalogStick;
    cmd.rightAnalog = _desiredStateCmd->rightAnalogStick;
    cmd.trigger_pressed = _desiredStateCmd->trigger_pressed;
  }
  _desired_command = cmd;
  _has_desired_command = true;
  _health.ok = (_desiredStateCmd != nullptr);
  _health.timestamp = _mgr ? _mgr->readTime() : 0.0;
  _updateLogBuffers();
}

void MdlDesiredState::_resetRc() {
  std::memset(&_rcCommand, 0, sizeof(_rcCommand));
  _rcCommand.mode = RC_mode::OFF;
}

void MdlDesiredState::_loadConfig() {
  _gamepad.zero();

  rtcore::ConfigTable config;
  if (_mgr && _mgr->getConfigTable("desired_state", config)) {
    rtcore::ConfigArray left;
    if (config.getArray("left_stick", left)) {
      _gamepad.leftStickAnalog[0] =
          static_cast<float>(left.getDoubleAt(0, 0.0));
      _gamepad.leftStickAnalog[1] =
          static_cast<float>(left.getDoubleAt(1, 0.0));
    }

    rtcore::ConfigArray right;
    if (config.getArray("right_stick", right)) {
      _gamepad.rightStickAnalog[0] =
          static_cast<float>(right.getDoubleAt(0, 0.0));
      _gamepad.rightStickAnalog[1] =
          static_cast<float>(right.getDoubleAt(1, 0.0));
    }

    _gamepad.a = config.getBool("trigger_pressed", _gamepad.a);
  }
}

void MdlDesiredState::_ensureDesiredCommand() {
  if (_desiredStateCmd) return;
  float dt = 0.f;
  if (_mgr) {
    dt = static_cast<float>(CLOCK_TO_SEC(_mgr->getStepPeriod()));
  }
  if (_control_params_cache.controller_dt > 0.f) {
    dt = static_cast<float>(_control_params_cache.controller_dt);
  }

  _desiredStateCmd = std::make_unique<DesiredStateCommand<float>>(
      &_gamepad, &_rcCommand, &_control_params_cache, &_state_estimate_cache, dt);
}

void MdlDesiredState::_resolveModules() {
  if (!_mgr) return;
  if (!_control_params_module) {
    _control_params_module = dynamic_cast<MdlControlParams*>(
        _mgr->findModule(CONTROL_PARAMS_NAME, 0));
  }
  if (!_state_estimator) {
    _state_estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
  if (!_operator_input) {
    _operator_input = dynamic_cast<MdlOperatorInput*>(
        _mgr->findModule(OPERATORINPUT_NAME, 0));
  }
}

void MdlDesiredState::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;

  const char* module_name = DESIREDSTATE_NAME;
  _logIds[0] = _logserver->registerVar(rtcore::LOG_FLOAT, 2, module_name,
                                       "desired_gamepad_left",
                                       reinterpret_cast<unsigned char*>(_log_gamepad_left));
  _logIds[1] = _logserver->registerVar(rtcore::LOG_FLOAT, 2, module_name,
                                       "desired_gamepad_right",
                                       reinterpret_cast<unsigned char*>(_log_gamepad_right));
  _logIds[2] = _logserver->registerVar(rtcore::LOG_FLOAT, 2, module_name,
                                       "desired_gamepad_triggers",
                                       reinterpret_cast<unsigned char*>(_log_trigger));
  _logIds[3] = _logserver->registerVar(rtcore::LOG_INT, 1, module_name,
                                       "desired_trigger_pressed",
                                       reinterpret_cast<unsigned char*>(&_log_trigger_pressed));
  _logIds[4] = _logserver->registerVar(rtcore::LOG_INT, 1, module_name,
                                       "desired_rc_mode",
                                       reinterpret_cast<unsigned char*>(&_log_rc_mode));
  _logIds[5] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module_name,
                                       "desired_rc_rpy",
                                       reinterpret_cast<unsigned char*>(_log_rc_rpy));
  _logIds[6] = _logserver->registerVar(rtcore::LOG_FLOAT, 1, module_name,
                                       "desired_rc_height",
                                       reinterpret_cast<unsigned char*>(&_log_rc_height));
}

void MdlDesiredState::_unregisterLogs() {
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

void MdlDesiredState::_updateLogBuffers() {
  _log_gamepad_left[0] = _gamepad.leftStickAnalog[0];
  _log_gamepad_left[1] = _gamepad.leftStickAnalog[1];
  _log_gamepad_right[0] = _gamepad.rightStickAnalog[0];
  _log_gamepad_right[1] = _gamepad.rightStickAnalog[1];
  _log_trigger[0] = _gamepad.leftTriggerAnalog;
  _log_trigger[1] = _gamepad.rightTriggerAnalog;
  _log_trigger_pressed = _gamepad.a ? 1 : 0;

  _log_rc_mode = static_cast<int>(_rcCommand.mode);
  _log_rc_rpy[0] = static_cast<float>(_rcCommand.rpy_des[0]);
  _log_rc_rpy[1] = static_cast<float>(_rcCommand.rpy_des[1]);
  _log_rc_rpy[2] = static_cast<float>(_rcCommand.rpy_des[2]);
  _log_rc_height = static_cast<float>(_rcCommand.height_variation);
}

}  // namespace quadruped
