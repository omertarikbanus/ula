/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLDESIREDSTATE_HH
#define QUADRUPED_MDLDESIREDSTATE_HH

#include <memory>

#include "control/ControlMessages.hh"
#include "input/DesiredStateCommand.h"
#include "input/GamepadCommand.h"
#include "input/rt_rc_interface.h"
#include "estimators/StateEstimatorTypes.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define DESIREDSTATE_NAME "MdlDesiredState"

class MdlControlParams;
class MdlStateEstimator;
class MdlOperatorInput;

class MdlDesiredState : public rtcore::Module {
 public:
  MdlDesiredState();
  ~MdlDesiredState() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  DesiredStateCommand<float>* desiredStateCommand() {
    return _desiredStateCmd.get();
  }
  GamepadCommand* gamepadCommand() { return &_gamepad; }
  rc_control_settings* rcCommand() { return &_rcCommand; }
  bool hasDesiredCommand() const { return _has_desired_command; }
  const DesiredCommand& desiredCommand() const { return _desired_command; }
  const HealthStatus& desiredStateHealth() const { return _health; }
  bool getDesiredCommand(DesiredCommand* out) const {
    if (!_has_desired_command || !out) return false;
    *out = _desired_command;
    return true;
  }

 private:
 void _loadConfig();
 void _resetRc();
 void _ensureDesiredCommand();
 void _resolveModules();
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers();

  GamepadCommand _gamepad;
  rc_control_settings _rcCommand{};
  std::unique_ptr<DesiredStateCommand<float>> _desiredStateCmd;
  RobotControlParameters _control_params_cache{};
  StateEstimate<float> _state_estimate_cache{};
  DesiredCommand _desired_command{};
  bool _has_desired_command = false;
  HealthStatus _health{};

  class MdlControlParams* _control_params_module = nullptr;
  class MdlStateEstimator* _state_estimator = nullptr;
  class MdlOperatorInput* _operator_input = nullptr;

  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[7] = {};
  float _log_gamepad_left[2] = {};
  float _log_gamepad_right[2] = {};
  float _log_trigger[2] = {};
  int _log_trigger_pressed = 0;
  int _log_rc_mode = 0;
  float _log_rc_rpy[3] = {};
  float _log_rc_height = 0.0f;
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLDESIREDSTATE_HH
