/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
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
    _controlParams.myValue = config.getDouble("myValue", _controlParams.myValue);
    _controlParams.testValue =
        config.getDouble("testValue", _controlParams.testValue);
    _controlParams.use_rc = config.getBool("use_rc", _controlParams.use_rc);

    readVec3(config, "stand_kp_cartesian", _controlParams.stand_kp_cartesian);
    readVec3(config, "stand_kd_cartesian", _controlParams.stand_kd_cartesian);
    _controlParams.stand_height =
        config.getDouble("stand_height", _controlParams.stand_height);
    readVec3(config, "kpCOM", _controlParams.kpCOM);
    readVec3(config, "kdCOM", _controlParams.kdCOM);
    readVec3(config, "kpBase", _controlParams.kpBase);
    readVec3(config, "kdBase", _controlParams.kdBase);
    readVec3(config, "max_torque", _controlParams.max_torque);
  }

  rtcore::ConfigTable user;
  if (_mgr && _mgr->getConfigTable("user_parameters", user)) {
    _userParams.cmpc_gait = user.getDouble("cmpc_gait", _userParams.cmpc_gait);
    _userParams.cmpc_x_drag =
        user.getDouble("cmpc_x_drag", _userParams.cmpc_x_drag);
    _userParams.cmpc_use_sparse =
        user.getDouble("cmpc_use_sparse", _userParams.cmpc_use_sparse);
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

    readVec3(user, "Q_pos", _userParams.Q_pos);
    readVec3(user, "Q_vel", _userParams.Q_vel);
    readVec3(user, "Q_ori", _userParams.Q_ori);
    readVec3(user, "Q_ang", _userParams.Q_ang);

    _userParams.R_control =
        user.getDouble("R_control", _userParams.R_control);
    _userParams.R_prev = user.getDouble("R_prev", _userParams.R_prev);

    readVec3(user, "two_leg_orient", _userParams.two_leg_orient);
    _userParams.stance_legs =
        user.getDouble("stance_legs", _userParams.stance_legs);

    _userParams.use_jcqp = user.getDouble("use_jcqp", _userParams.use_jcqp);
    _userParams.jcqp_max_iter =
        user.getDouble("jcqp_max_iter", _userParams.jcqp_max_iter);
    _userParams.jcqp_rho = user.getDouble("jcqp_rho", _userParams.jcqp_rho);
    _userParams.jcqp_sigma =
        user.getDouble("jcqp_sigma", _userParams.jcqp_sigma);
    _userParams.jcqp_alpha =
        user.getDouble("jcqp_alpha", _userParams.jcqp_alpha);
    _userParams.jcqp_terminate =
        user.getDouble("jcqp_terminate", _userParams.jcqp_terminate);

    readVec3(user, "Swing_Kp_cartesian", _userParams.Swing_Kp_cartesian);
    readVec3(user, "Swing_Kd_cartesian", _userParams.Swing_Kd_cartesian);
    readVec3(user, "Swing_Kp_joint", _userParams.Swing_Kp_joint);
    readVec3(user, "Swing_Kd_joint", _userParams.Swing_Kd_joint);
    readVec3(user, "Swing_step_offset", _userParams.Swing_step_offset);
    _userParams.Swing_traj_height =
        user.getDouble("Swing_traj_height", _userParams.Swing_traj_height);
    _userParams.Swing_use_tau_ff =
        user.getDouble("Swing_use_tau_ff", _userParams.Swing_use_tau_ff);

    readVec3(user, "RPC_Q_p", _userParams.RPC_Q_p);
    readVec3(user, "RPC_Q_theta", _userParams.RPC_Q_theta);
    readVec3(user, "RPC_Q_dp", _userParams.RPC_Q_dp);
    readVec3(user, "RPC_Q_dtheta", _userParams.RPC_Q_dtheta);
    readVec3(user, "RPC_R_r", _userParams.RPC_R_r);
    readVec3(user, "RPC_R_f", _userParams.RPC_R_f);
    readVec3(user, "RPC_H_r_trans", _userParams.RPC_H_r_trans);
    readVec3(user, "RPC_H_r_rot", _userParams.RPC_H_r_rot);
    readVec3(user, "RPC_H_theta0", _userParams.RPC_H_theta0);
    readVec3(user, "RPC_H_phi0", _userParams.RPC_H_phi0);
    readVec3(user, "RPC_inertia", _userParams.RPC_inertia);
    readVec3(user, "RPC_gravity", _userParams.RPC_gravity);
    readVec3(user, "RPC_filter", _userParams.RPC_filter);

    _userParams.RPC_mass =
        user.getDouble("RPC_mass", _userParams.RPC_mass);
    _userParams.RPC_mu = user.getDouble("RPC_mu", _userParams.RPC_mu);
    _userParams.RPC_use_pred_comp = user.getDouble(
        "RPC_use_pred_comp", _userParams.RPC_use_pred_comp);
    _userParams.RPC_use_async_filt = user.getDouble(
        "RPC_use_async_filt", _userParams.RPC_use_async_filt);
    _userParams.RPC_visualize_pred = user.getDouble(
        "RPC_visualize_pred", _userParams.RPC_visualize_pred);
    _userParams.RPC_use_separate = user.getDouble(
        "RPC_use_separate", _userParams.RPC_use_separate);

    readVec3(user, "des_p", _userParams.des_p);
    readVec3(user, "des_theta", _userParams.des_theta);
    readVec3(user, "des_dp", _userParams.des_dp);
    readVec3(user, "des_dtheta", _userParams.des_dtheta);
    readVec3(user, "des_theta_max", _userParams.des_theta_max);
    readVec3(user, "des_dp_max", _userParams.des_dp_max);
    readVec3(user, "des_dtheta_max", _userParams.des_dtheta_max);

    _userParams.gait_type =
        user.getDouble("gait_type", _userParams.gait_type);
    _userParams.gait_period_time =
        user.getDouble("gait_period_time", _userParams.gait_period_time);
    _userParams.gait_switching_phase = user.getDouble(
        "gait_switching_phase", _userParams.gait_switching_phase);
    _userParams.gait_override =
        user.getDouble("gait_override", _userParams.gait_override);
    _userParams.gait_max_leg_angle =
        user.getDouble("gait_max_leg_angle", _userParams.gait_max_leg_angle);
    _userParams.gait_max_stance_time = user.getDouble(
        "gait_max_stance_time", _userParams.gait_max_stance_time);
    _userParams.gait_min_stance_time = user.getDouble(
        "gait_min_stance_time", _userParams.gait_min_stance_time);
  }
}

}  // namespace quadruped
