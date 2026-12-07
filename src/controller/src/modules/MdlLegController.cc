/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlLegController.hh"

#include "estimators/StateEstimatorTypes.hh"
#include "modules/MdlControlParams.hh"
#include "modules/MdlWBIC.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/ModuleManager.hh"

#include <algorithm>

namespace quadruped {

MdlLegController::MdlLegController()
    : Module(LEGCONTROLLER_NAME, 0, MULTI_USER) {}

MdlLegController::~MdlLegController() = default;

void MdlLegController::init() {
  _motorhw = MotorHW::instance();
  _imuhw = IMUHW::instance();
  std::string urdf_path = "/app/src/controller/models/go2/go2.urdf";
  bool sphere_foot = false;
  rtcore::ConfigTable simConfig;
  if (_mgr && _mgr->getConfigTable("simulation", simConfig)) {
    std::string config_path = simConfig.getString("urdf_path");
    if (!config_path.empty()) {
      urdf_path = config_path;
    }
    sphere_foot = simConfig.getBool("sphere_foot", false);
  }

  // B4: a failed URDF parse is fatal. The parser's fallback model is empty
  // (and uninitialized) -- continuing would mean controlling the robot with
  // garbage kinematics, which is exactly how the 2026-10-21 loopback runs
  // "passed" with the URDF silently missing.
  bool urdf_ok = false;
  try {
    _quadruped_storage = std::make_unique<Quadruped<float>>(
        ParseURDFtoQuadruped<float>(urdf_path, RobotType::MINI_CHEETAH,
                                    &urdf_ok, sphere_foot));
  } catch ( const std::exception& e ) {
    // The parser's number reads throw on unparsable values; fail cleanly
    // like every other parse error instead of terminating during init.
    _mgr->fatalError(LEGCONTROLLER_NAME,
                     "URDF parse threw for '%s': %s",
                     urdf_path.c_str(), e.what());
    return;
  }
  if (!urdf_ok) {
    _mgr->fatalError(LEGCONTROLLER_NAME,
                     "URDF parse failed for '%s' -- refusing to run with an "
                     "empty robot model",
                     urdf_path.c_str());
    return;
  }
  _quadruped = _quadruped_storage.get();
  _legController = std::make_unique<LegController<float>>(*_quadruped);

  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
  if (_mgr) {
    _control_params = dynamic_cast<MdlControlParams*>(
        _mgr->findModule(CONTROL_PARAMS_NAME, 0));
    _wbic = dynamic_cast<MdlWBIC*>(_mgr->findModule(WBICMODULE_NAME, 0));
  }
}

void MdlLegController::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
  _legController.reset();
  _quadruped_storage.reset();
  _motorhw = nullptr;
  _imuhw = nullptr;
}

void MdlLegController::activate() {
  if (!_motorhw) return;
  _has_external_command = false;
  _external_command.reset();
  for (float& tau_ff : _last_tau_ff) {
    tau_ff = 0.0f;
  }
  if (_legController) {
    _legController->zeroCommand();
    _legController->setEnabled(true);
  }
  for (int axis = 0; axis < 12; ++axis) {
    _motorhw->grab(axis);
    _motorhw->enable(axis);
    MotorHW::cmd_t zero_cmd{};
    _motorhw->setCommand(axis, zero_cmd);
  }
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
  if (_mgr) {
    if (!_control_params) {
      _control_params = dynamic_cast<MdlControlParams*>(
          _mgr->findModule(CONTROL_PARAMS_NAME, 0));
    }
    if (!_wbic) {
      _wbic = dynamic_cast<MdlWBIC*>(_mgr->findModule(WBICMODULE_NAME, 0));
    }
  }
}

void MdlLegController::deactivate() {
  if (!_motorhw) return;
  _has_external_command = false;
  _external_command.reset();
  if (_legController) {
    _legController->zeroCommand();
    _legController->setEnabled(false);
  }
  for (float& tau_ff : _last_tau_ff) {
    tau_ff = 0.0f;
  }
  for (int axis = 0; axis < 12; ++axis) {
    MotorHW::cmd_t zero_cmd{};
    _motorhw->setCommand(axis, zero_cmd);
    _motorhw->release(axis);
    _motorhw->disable(axis);
  }
}

void MdlLegController::update() {
  if (!_motorhw || !_legController || !_quadruped) return;
  if (_mgr) {
    if (!_control_params) {
      _control_params = dynamic_cast<MdlControlParams*>(
          _mgr->findModule(CONTROL_PARAMS_NAME, 0));
    }
    if (!_wbic) {
      _wbic = dynamic_cast<MdlWBIC*>(_mgr->findModule(WBICMODULE_NAME, 0));
    }
  }
  _updateLegData();
  if (_control_params) {
    const auto* control_params = _control_params->controlParams();
    if (control_params) {
      _max_torque = control_params->max_torque.cast<float>();
    }
  }
  bool used_external = false;
  if (_has_external_command) {
    _applyLegCommand(_external_command);
    _has_external_command = false;
    used_external = true;
  }
  if (!used_external && (!_wbic || !_wbic->hasValidCommand())) {
    _legController->zeroCommand();
  }
  applyCommands();
  _updateLogBuffers();
}

void MdlLegController::setLegCommand(const LegCommand& cmd) {
  _external_command = cmd;
  _has_external_command = true;
}

void MdlLegController::_applyLegCommand(const LegCommand& cmd) {
  if (!_legController) return;
  for (int leg = 0; leg < 4; ++leg) {
    _legController->commands[leg] = cmd.commands[leg];
  }
}

void MdlLegController::_updateLegData() {
  if (!_quadruped) return;
  // World down in body coordinates, only used when sphere_foot is on.
  Vec3<float> down(0.f, 0.f, -1.f);
  if (_quadruped->_sphereFoot) {
    IMUHW::imudata_t imu;
    if (_imuhw && _imuhw->getLastReading(0, imu)) {
      Eigen::Quaterniond orientation(imu.q.v[0], imu.q.v[1], imu.q.v[2],
                                     imu.q.v[3]);
      orientation.normalize();
      down = (ori::quaternionToRotationMatrix(
                  ori::quaternionToVector(orientation)) *
              Eigen::Vector3d(0, 0, -1))
                 .cast<float>();
    }
  }
  for (int leg = 0; leg < 4; ++leg) {
    auto& data = _legController->datas[leg];
    for (int joint = 0; joint < 3; ++joint) {
      int axis = leg * 3 + joint;
      _motorhw->getState(axis, _jointState[axis]);
      data.q(joint) = static_cast<float>(_jointState[axis].pos);
      data.qd(joint) = static_cast<float>(_jointState[axis].vel);
      data.tauEstimate(joint) = static_cast<float>(_jointState[axis].tau);
    }

    computeLegJacobianAndPosition<float>(*_quadruped, data.q, &data.J, &data.p,
                                         leg, down);
    data.v = data.J * data.qd;
  }
}

void MdlLegController::applyCommands() {
  if (!_motorhw || !_legController) return;

  for (int leg = 0; leg < 4; ++leg) {
    auto& cmd = _legController->commands[leg];
    auto& data = _legController->datas[leg];

    Vec3<float> legTorque = cmd.tauFeedForward;
    Vec3<float> footForce = cmd.forceFeedForward;

    footForce += cmd.kpCartesian * (cmd.pDes - data.p);
    footForce += cmd.kdCartesian * (cmd.vDes - data.v);

    legTorque += data.J.transpose() * footForce;

    data.tauEstimate = legTorque + cmd.kpJoint * (cmd.qDes - data.q) +
                       cmd.kdJoint * (cmd.qdDes - data.qd);

    for (int joint = 0; joint < 3; ++joint) {
      int axis = leg * 3 + joint;
      const float kp = static_cast<float>(cmd.kpJoint(joint, joint));
      const float kd = static_cast<float>(cmd.kdJoint(joint, joint));
      const float q_err = static_cast<float>(cmd.qDes(joint) - data.q(joint));
      const float qd_err = static_cast<float>(cmd.qdDes(joint) - data.qd(joint));
      float total_tau = data.tauEstimate(joint);
      const float limit = _max_torque(joint);
      if (limit > 0.0f) {
        total_tau = std::clamp(total_tau, -limit, limit);
      }
      data.tauEstimate(joint) = total_tau;
      const float tau_ff = total_tau - kp * q_err - kd * qd_err;
      _last_tau_ff[axis] = tau_ff;
      MotorHW::cmd_t motor_cmd;
      motor_cmd.pos = static_cast<double>(cmd.qDes(joint));
      motor_cmd.vel = static_cast<double>(cmd.qdDes(joint));
      motor_cmd.tau = static_cast<double>(tau_ff);
      motor_cmd.kp = static_cast<double>(kp);
      motor_cmd.kd = static_cast<double>(kd);
      _motorhw->setCommand(axis, motor_cmd);
    }
  }
}

void MdlLegController::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;

  const char* module_name = LEGCONTROLLER_NAME;
  _logIds[0] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name, "q",
                                       reinterpret_cast<unsigned char*>(_log_q));
  _logIds[1] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name, "qd",
                                       reinterpret_cast<unsigned char*>(_log_qd));
  _logIds[2] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name, "tau_cmd",
                                       reinterpret_cast<unsigned char*>(_log_tau_cmd));
  _logIds[3] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name, "q_des",
                                       reinterpret_cast<unsigned char*>(_log_q_des));
  _logIds[4] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name, "qd_des",
                                       reinterpret_cast<unsigned char*>(_log_qd_des));
  _logIds[5] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module_name, "tau_ff",
                                       reinterpret_cast<unsigned char*>(_log_tau_ff));
}

void MdlLegController::_unregisterLogs() {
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

void MdlLegController::_updateLogBuffers() {
  if (!_legController) return;

  for (int leg = 0; leg < 4; ++leg) {
    const auto& data = _legController->datas[leg];
    const auto& cmd = _legController->commands[leg];
    for (int joint = 0; joint < 3; ++joint) {
      const int idx = leg * 3 + joint;
      _log_q[idx] = data.q(joint);
      _log_qd[idx] = data.qd(joint);
      _log_tau_cmd[idx] = data.tauEstimate(joint);
      _log_q_des[idx] = cmd.qDes(joint);
      _log_qd_des[idx] = cmd.qdDes(joint);
      _log_tau_ff[idx] = _last_tau_ff[idx];
    }
  }
}

}  // namespace quadruped
