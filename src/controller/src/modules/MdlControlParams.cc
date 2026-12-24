/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlControlParams.hh"

#include <cstdlib>
#include <iomanip>
#include <ostream>

#include "rtcore/ClockHW.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace {
void readVec3(const rtcore::ConfigTable& table, const char* key,
              quadruped::Vec3<double>& value) {
  rtcore::ConfigArray arr;
  if (table.getArray(key, arr)) {
    value[0] = arr.getDoubleAt(0, value[0]);
    value[1] = arr.getDoubleAt(1, value[1]);
    value[2] = arr.getDoubleAt(2, value[2]);
  }
}
}  // namespace

namespace quadruped {

MdlControlParams::MdlControlParams()
    : Module(CONTROL_PARAMS_NAME, 0, MULTI_USER) {}

void MdlControlParams::init() {
  _loadConfig();
}

void MdlControlParams::uninit() {}

void MdlControlParams::activate() {
  _loadConfig();
}

void MdlControlParams::deactivate() {}

void MdlControlParams::update() {
  if (_mgr) {
    _controlParams.controller_dt = CLOCK_TO_SEC(_mgr->getStepPeriod());
  }
}

void MdlControlParams::setControlMode(ControlMode mode) {
  _controlParams.control_mode = static_cast<double>(mode);
  _override_control_mode = true;
}

bool MdlControlParams::parityDumpEnabled() {
  static const bool enabled = std::getenv("QUADCONTROL_PARITY_DUMP") != nullptr;
  return enabled;
}

void MdlControlParams::dumpEffectiveParameters(std::ostream& out) const {
  const auto& c = _controlParams;
  const auto& u = _userParams;
  auto vec3 = [&out](const char* name, const Vec3<double>& v) {
    out << "PARITY " << name << "=" << std::fixed << std::setprecision(3)
        << v[0] << " " << v[1] << " " << v[2] << "\n";
  };
  vec3("max_torque", c.max_torque);
  out << "PARITY contact_mu=" << std::fixed << std::setprecision(3)
      << u.contact_mu << "\n";
  out << "PARITY body_height=" << u.body_height << "\n";
  vec3("Kp_body", u.Kp_body);
  vec3("Kd_body", u.Kd_body);
  vec3("Kp_ori", u.Kp_ori);
  vec3("Kd_ori", u.Kd_ori);
  vec3("Kp_foot", u.Kp_foot);
  vec3("Kd_foot", u.Kd_foot);
  vec3("Kp_joint", u.Kp_joint);
  vec3("Kd_joint", u.Kd_joint);
  // The RL pipeline lets [rl_command_source] override this separable knob
  // (MdlRLLocomotionState::loadFloatingBaseWeight_), so report the value that
  // actually reaches the QP rather than the [user_parameters] default. The spec
  // requires the effective value be stated alongside any compared results.
  double effective_fbw = u.floating_base_weight;
  rtcore::ConfigTable rl_cfg;
  if (_mgr && _mgr->getConfigTable("rl_command_source", rl_cfg)) {
    effective_fbw = rl_cfg.getDouble("floating_base_weight", effective_fbw);
  }
  out << "PARITY floating_base_weight=" << effective_fbw << "\n";
  out << "PARITY control_mode=" << c.control_mode << "\n";
  out.flush();
}

void MdlControlParams::_loadConfig() {
  if (_mgr) {
    _controlParams.controller_dt = CLOCK_TO_SEC(_mgr->getStepPeriod());
  }

  rtcore::ConfigTable config;
  if (_mgr && _mgr->getConfigTable("control_parameters", config)) {
    _controlParams.controller_dt =
        config.getDouble("controller_dt", _controlParams.controller_dt);
    if (!_override_control_mode) {
      _controlParams.control_mode =
          config.getDouble("control_mode", _controlParams.control_mode);
    }
    _controlParams.use_rc = config.getBool("use_rc", _controlParams.use_rc);

    readVec3(config, "stand_kp_cartesian", _controlParams.stand_kp_cartesian);
    readVec3(config, "stand_kd_cartesian", _controlParams.stand_kd_cartesian);
    _controlParams.stand_height =
        config.getDouble("stand_height", _controlParams.stand_height);
    readVec3(config, "max_torque", _controlParams.max_torque);
  }

  rtcore::ConfigTable user;
  if (_mgr && _mgr->getConfigTable("user_parameters", user)) {
    _userParams.cmpc_gait = user.getDouble("cmpc_gait", _userParams.cmpc_gait);
    _userParams.cmpc_x_drag =
        user.getDouble("cmpc_x_drag", _userParams.cmpc_x_drag);
    _userParams.cmpc_async_solve =
        user.getDouble("cmpc_async_solve", _userParams.cmpc_async_solve);
    _userParams.use_wbc = user.getDouble("use_wbc", _userParams.use_wbc);
    _userParams.cmpc_bonus_swing =
        user.getDouble("cmpc_bonus_swing", _userParams.cmpc_bonus_swing);
    _userParams.contact_mu =
        user.getDouble("contact_mu", _userParams.contact_mu);
    _userParams.body_height =
        user.getDouble("body_height", _userParams.body_height);
    _userParams.floating_base_weight = user.getDouble(
        "floating_base_weight", _userParams.floating_base_weight);

    readVec3(user, "Kp_body", _userParams.Kp_body);
    readVec3(user, "Kd_body", _userParams.Kd_body);
    readVec3(user, "Kp_ori", _userParams.Kp_ori);
    readVec3(user, "Kd_ori", _userParams.Kd_ori);
    readVec3(user, "Kp_foot", _userParams.Kp_foot);
    readVec3(user, "Kd_foot", _userParams.Kd_foot);
    readVec3(user, "Kp_joint", _userParams.Kp_joint);
    readVec3(user, "Kd_joint", _userParams.Kd_joint);
  }
}

}  // namespace quadruped
