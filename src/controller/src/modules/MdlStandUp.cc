/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include "modules/MdlStandUp.hh"

#include "modules/MdlControlParams.hh"
#include "modules/MdlLegController.hh"
#include "rtcore/ModuleManager.hh"
#include "rtcore/LogMsg.hh"

namespace quadruped {

MdlStandUp::MdlStandUp() : Module(STANDUPMODULE_NAME, 0, MULTI_USER) {}

void MdlStandUp::init() {
  _last_command.reset();
  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
}

void MdlStandUp::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
}

void MdlStandUp::activate() {
  _iter = 0;
  _last_command.reset();
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
}

void MdlStandUp::deactivate() {}

void MdlStandUp::_captureInitialFootPos() {
  auto* leg_controller =
      _leg_controller_module ? _leg_controller_module->legController() : nullptr;
  if (!leg_controller) return;
  for (int leg_idx = 0; leg_idx < 4; ++leg_idx) {
    _iniFootPos[leg_idx] = leg_controller->datas[leg_idx].p;
  }
}

void MdlStandUp::update() {
  float progress = 0.0f;
  bool active = false;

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

  if (!_control_params_module || !_leg_controller_module) {
    return;
  }
  _control_params_cache = *_control_params_module->controlParams();
  auto* leg = _leg_controller_module->legController();
  auto* quad = _leg_controller_module->quadruped();
  if (!leg || !quad) {
    return;
  }

  active = true;
  if (_iter == 0) {
    _captureInitialFootPos();
  }
  ++_iter;

  if (quad->_robotType == RobotType::MINI_CHEETAH) {
    const float hMax =
        static_cast<float>(_control_params_cache.stand_height);
    progress = .2f * static_cast<float>(_iter) *
               static_cast<float>(_control_params_cache.controller_dt);
    if (progress > 1.0f) {
      progress = 1.0f;
    }

    LegCommand leg_cmd{};
    leg_cmd.reset();
    // Stand-up foot gains come from control_params.toml
    // (stand_kp/kd_cartesian), not from hardcoded values: the vertical
    // term carries the whole body weight, so the usable gain depends on
    // the robot's mass.  Quasi-statically the body settles at
    // hMax - m*g/(4*kp_z); a gain sized for a lighter robot can be too
    // weak to lift at all (the old hardcoded 100 could not hold the
    // ~15 kg Go2 model up, which is why its feet never tracked).
    for (int i = 0; i < 4; ++i) {
      leg_cmd.commands[i].kpCartesian = _control_params_cache
                                             .stand_kp_cartesian.cast<float>()
                                             .asDiagonal();
      leg_cmd.commands[i].kdCartesian = _control_params_cache
                                             .stand_kd_cartesian.cast<float>()
                                             .asDiagonal();

      leg_cmd.commands[i].pDes = _iniFootPos[i];
      leg_cmd.commands[i].pDes[2] =
          progress * (-hMax) + (1.0f - progress) * _iniFootPos[i][2];
    }
    ModeCommand mode_cmd{};
    mode_cmd.mode = toControlMode(_control_params_cache.control_mode);
    leg_cmd.source_mode = mode_cmd.mode;
    leg_cmd.timestamp = _mgr ? _mgr->readTime() : 0.0;
    _leg_controller_module->setLegCommand(leg_cmd);
    _last_command = leg_cmd;
  } else {
    _last_command.reset();
  }

  _updateLogBuffers(progress, active);
}

void MdlStandUp::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;

  const char* module_name = STANDUPMODULE_NAME;
  _logIds[0] = _logserver->registerVar(rtcore::LOG_INT, 1, module_name,
                                       "standup_active",
                                       reinterpret_cast<unsigned char*>(&_log_active));
  _logIds[1] = _logserver->registerVar(rtcore::LOG_INT, 1, module_name,
                                       "standup_iter",
                                       reinterpret_cast<unsigned char*>(&_log_iter));
  _logIds[2] = _logserver->registerVar(rtcore::LOG_INT, 1, module_name,
                                       "standup_control_mode",
                                       reinterpret_cast<unsigned char*>(&_log_control_mode));
  _logIds[3] = _logserver->registerVar(rtcore::LOG_FLOAT, 1, module_name,
                                       "standup_progress",
                                       reinterpret_cast<unsigned char*>(&_log_progress));
  _logIds[4] = _logserver->registerVar(rtcore::LOG_FLOAT, 4, module_name,
                                       "standup_foot_z_des",
                                       reinterpret_cast<unsigned char*>(_log_foot_z_des));
}

void MdlStandUp::_unregisterLogs() {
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

void MdlStandUp::_updateLogBuffers(float progress, bool active) {
  _log_active = active ? 1 : 0;
  _log_iter = active ? _iter : 0;
  _log_control_mode = -1;
  _log_control_mode = static_cast<int>(_control_params_cache.control_mode);
  _log_progress = progress;
  if (!active) {
    for (auto& val : _log_foot_z_des) {
      val = 0.0f;
    }
    return;
  }
  for (int leg_idx = 0; leg_idx < 4; ++leg_idx) {
    _log_foot_z_des[leg_idx] = _last_command.commands[leg_idx].pDes[2];
  }
}

}  // namespace quadruped
