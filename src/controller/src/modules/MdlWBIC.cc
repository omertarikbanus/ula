/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlWBIC.hh"

#include <algorithm>
#include <iterator>
#include <string>

#include "math/orientation_tools.h"
#include "modules/MdlControlParams.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlStateEstimator.hh"
#include "hardware/MotorHW.hh"
#include "core/LogVars.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

namespace core = ula::core;

MdlWBIC::MdlWBIC() : Module(WBICMODULE_NAME, 0, MULTI_USER) {}

void MdlWBIC::init() {
  _wbcData.setZero();
  _has_command = false;
  _has_valid_output = false;
  _prev_contact_state = Vec4<float>::Ones();
  _disturbance_enable = false;
  _disturbance_stacked_solve = true;
  _disturbance_cut_off_freq = 500.0f;
  _foot_body_force = false;
  _model.reset();
  _observer = {};
  _disturbance = {};
  _zeroForces();
  std::fill(std::begin(_measured_torque), std::end(_measured_torque), 0.0f);

  rtcore::ConfigTable se_config;
  if (_mgr && _mgr->getConfigTable("state_estimator", se_config)) {
    _disturbance_enable =
        se_config.getBool("contact_consistent_estimator_enable", false);
    _disturbance_stacked_solve =
        se_config.getBool("contact_consistent_stacked_solve_enable", true);
    _disturbance_cut_off_freq = static_cast<float>(se_config.getDouble(
        "contact_consistent_cut_off_freq", _disturbance_cut_off_freq));
    const std::string source =
        se_config.getString("foot_force_source", "per_leg");
    if (source == "foot_body") {
      _foot_body_force = true;
      _disturbance_stacked_solve = true;
    } else if (source != "per_leg") {
      _mgr->warning(WBICMODULE_NAME,
                    "unknown foot_force_source '%s'; expected per_leg or "
                    "foot_body. Falling back to per_leg.",
                    source.c_str());
    }
  }

  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
  _findModules();
}

void MdlWBIC::uninit() {
  unregisterLogVars(_mgr, _logserver, _logIds, std::size(_logIds));
}

void MdlWBIC::activate() {
  _loadModel();
  clearCommand();
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
  _findModules();
}

void MdlWBIC::deactivate() {
  clearCommand();
}

void MdlWBIC::update() {
  // The model comes before the lookup: where this module is added before the leg
  // controller, as in EnvPool, the first tick gives no output.
  _loadModel();
  _findModules();
  if (_leg_controller_module) {
    _last_leg_controller = _leg_controller_module->legController();
  }

  _has_valid_output = false;
  if (_model && _last_leg_controller) {
    if (_state_estimator) {
      _last_state = _state_estimator->getCheetahStateEstimate();
    }
    const auto* params =
        _control_params ? _control_params->userParams() : nullptr;
    if (!_has_command) {
      _wbcData.setZero();
    } else if (_state_estimator && params) {
      _run(*params);
    }
  }

  _updateLogs();
  _has_command = false;
}

void MdlWBIC::_findModules() {
  if (!_mgr) return;
  if (!_control_params) {
    _control_params = dynamic_cast<MdlControlParams*>(
        _mgr->findModule(CONTROL_PARAMS_NAME, 0));
  }
  if (!_leg_controller_module) {
    _leg_controller_module = dynamic_cast<MdlLegController*>(
        _mgr->findModule(LEGCONTROLLER_NAME, 0));
  }
  if (!_state_estimator) {
    _state_estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
}

void MdlWBIC::_loadModel() {
  if (_model || !_leg_controller_module) return;
  auto* quad = _leg_controller_module->quadruped();
  if (quad) _model = quad->robotModel();
}

void MdlWBIC::_run(const MIT_UserParameters& params) {
  auto* quad = _leg_controller_module->quadruped();
  const auto* legs = _last_leg_controller->datas;

  core::RobotState<float> state;
  state.orientation = _last_state.orientation;
  state.position = _last_state.position;
  state.omega_body = _last_state.omegaBody;
  state.v_body = _last_state.vBody;
  Vec3<float> foot_world[4];
  for (int leg = 0; leg < 4; ++leg) {
    state.q.segment<3>(3 * leg) = legs[leg].q;
    state.qd.segment<3>(3 * leg) = legs[leg].qd;
    foot_world[leg] = _last_state.position +
                      _last_state.rBody.transpose() *
                          (quad->getHipLocation(leg) + legs[leg].p);
  }

  // _wbcData keeps the command as it came, for the logs.
  LocomotionCtrlData<float> command = _wbcData;
  core::alignSwingStart<float>(_prev_contact_state, foot_world, command);

  core::WholeBodyConfig<float> config;
  config.kp_ori = params.Kp_ori.cast<float>();
  config.kd_ori = params.Kd_ori.cast<float>();
  config.kp_body = params.Kp_body.cast<float>();
  config.kd_body = params.Kd_body.cast<float>();
  config.kp_foot = params.Kp_foot.cast<float>();
  config.kd_foot = params.Kd_foot.cast<float>();
  config.contact_mu = static_cast<float>(params.contact_mu);
  config.base_weight = _floating_base_weight;
  config.knee_lower_limit = quad->_kneeLowerLimit;

  core::Dynamics<float> dynamics;
  core::WholeBodyOutput<float> output;
  const bool have_dynamics =
      core::computeDynamics<float>(*_model, state, dynamics);
  _has_valid_output =
      have_dynamics && core::solveWholeBody<float, double>(
                           config, state, dynamics, command, output);
  if (_has_valid_output) {
    _logSolution(state, dynamics, output);
    core::applyKneeFloor<float>(config.knee_lower_limit, state.q, output);
    _writeLegCommands(params, output);
  }
  if (_disturbance_enable) {
    _estimateForces(state, have_dynamics ? &dynamics : nullptr,
                    command.contact_state);
  }
}

// vDes and kdCartesian keep what the MPC wrote.
void MdlWBIC::_writeLegCommands(const MIT_UserParameters& params,
                                const core::WholeBodyOutput<float>& output) {
  for (int leg = 0; leg < 4; ++leg) {
    auto& cmd = _last_leg_controller->commands[leg];
    const Vec3<float> v_des = cmd.vDes;
    const Mat3<float> kd_cartesian = cmd.kdCartesian;
    cmd.zero();
    cmd.vDes = v_des;
    cmd.kdCartesian = kd_cartesian;
    cmd.tauFeedForward = output.tau_ff.segment<3>(3 * leg);
    cmd.qDes = output.q_des.segment<3>(3 * leg);
    cmd.qdDes = output.qd_des.segment<3>(3 * leg);
    cmd.kpJoint.diagonal() = params.Kp_joint.cast<float>();
    cmd.kdJoint.diagonal() = params.Kd_joint.cast<float>();
  }
}

void MdlWBIC::_estimateForces(const core::RobotState<float>& state,
                              const core::Dynamics<float>* dynamics,
                              const Vec4<float>& contact_state) {
  MotorHW* motorhw = MotorHW::instance();
  if (!motorhw || !_control_params->controlParams()) return;
  Vec12<float> torque;
  for (int axis = 0; axis < 12; ++axis) {
    MotorHW::state_t joint{};
    motorhw->getState(axis, joint);
    torque[axis] = static_cast<float>(joint.tau);
    _measured_torque[axis] = torque[axis];
  }
  // A NaN would stay in the filters for good.
  if (!dynamics || !torque.allFinite()) {
    _zeroForces();
    return;
  }

  const float dt =
      static_cast<float>(_control_params->controlParams()->controller_dt);
  core::updateForceObserver<float>(_observer, state, *dynamics, torque,
                                   _disturbance_cut_off_freq, dt);
  if (_disturbance_stacked_solve) {
    const Eigen::Matrix<float, 15, 1> force = _disturbance.solve(
        state, *dynamics, _observer.tau_d, torque, contact_state);
    std::copy_n(force.data(), 12, _dist_foot_force);
    std::copy_n(force.data() + 12, 3, _dist_body_force);
    std::copy_n(_disturbance.jointAcc().data(), 12, _dist_joint_acc);
  }
  for (int leg = 0; leg < 4; ++leg) {
    const Vec3<float> force =
        core::legForce<float>(*dynamics, _observer.tau_d, leg, core::kForceClampN);
    std::copy_n(force.data(), 3, _dist_leg_force + 3 * leg);
  }
}

void MdlWBIC::_zeroForces() {
  std::fill(std::begin(_dist_foot_force), std::end(_dist_foot_force), 0.0f);
  std::fill(std::begin(_dist_body_force), std::end(_dist_body_force), 0.0f);
  std::fill(std::begin(_dist_joint_acc), std::end(_dist_joint_acc), 0.0f);
  std::fill(std::begin(_dist_leg_force), std::end(_dist_leg_force), 0.0f);
}

void MdlWBIC::setCommand(const LocomotionCtrlData<float>& command) {
  _wbcData = command;
  _has_command = true;
}

void MdlWBIC::clearCommand() {
  _wbcData.setZero();
  _has_command = false;
  _has_valid_output = false;
  _prev_contact_state = Vec4<float>::Ones();
}

void MdlWBIC::setFloatingBaseWeight(float weight) {
  _floating_base_weight = weight;
}

void MdlWBIC::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;

  const char* module = WBICMODULE_NAME;
  _logIds[0] = _logserver->registerVar(rtcore::LOG_FLOAT, 4, module, "wbc_contact_est",
                                       reinterpret_cast<unsigned char*>(_contact_est));
  _logIds[1] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_Fr_des",
                                       reinterpret_cast<unsigned char*>(_fr_des));
  _logIds[2] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_Fr",
                                       reinterpret_cast<unsigned char*>(_fr));
  _logIds[3] = _logserver->registerVar(rtcore::LOG_FLOAT, 4, module, "wbc_body_ori_cmd",
                                       reinterpret_cast<unsigned char*>(_body_ori_cmd));
  _logIds[4] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module, "wbc_body_pos_cmd",
                                       reinterpret_cast<unsigned char*>(_body_pos_cmd));
  _logIds[5] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module, "wbc_body_vel_cmd",
                                       reinterpret_cast<unsigned char*>(_body_vel_cmd));
  _logIds[6] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module, "wbc_body_ang_vel_cmd",
                                       reinterpret_cast<unsigned char*>(_body_ang_vel_cmd));
  _logIds[7] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module, "wbc_body_pos",
                                       reinterpret_cast<unsigned char*>(_body_pos));
  _logIds[8] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module, "wbc_body_vel",
                                       reinterpret_cast<unsigned char*>(_body_vel));
  _logIds[9] = _logserver->registerVar(rtcore::LOG_FLOAT, 4, module, "wbc_body_ori",
                                       reinterpret_cast<unsigned char*>(_body_ori));
  _logIds[10] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module, "wbc_body_ang_vel",
                                        reinterpret_cast<unsigned char*>(_body_ang_vel));
  _logIds[11] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_pos_cmd",
                                        reinterpret_cast<unsigned char*>(_foot_pos_cmd));
  _logIds[12] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_vel_cmd",
                                        reinterpret_cast<unsigned char*>(_foot_vel_cmd));
  _logIds[13] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_acc_cmd",
                                        reinterpret_cast<unsigned char*>(_foot_acc_cmd));
  _logIds[14] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_pos",
                                        reinterpret_cast<unsigned char*>(_foot_pos));
  _logIds[15] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_vel",
                                        reinterpret_cast<unsigned char*>(_foot_vel));
  _logIds[16] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_local_pos",
                                        reinterpret_cast<unsigned char*>(_foot_local_pos));
  _logIds[17] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_local_vel",
                                        reinterpret_cast<unsigned char*>(_foot_local_vel));
  _logIds[18] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jpos_cmd",
                                        reinterpret_cast<unsigned char*>(_jpos_cmd));
  _logIds[19] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jvel_cmd",
                                        reinterpret_cast<unsigned char*>(_jvel_cmd));
  _logIds[20] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jacc_cmd",
                                        reinterpret_cast<unsigned char*>(_jacc_cmd));
  _logIds[21] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jpos",
                                        reinterpret_cast<unsigned char*>(_jpos));
  _logIds[22] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jvel",
                                        reinterpret_cast<unsigned char*>(_jvel));
  if (_disturbance_enable) {
    _logIds[23] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, module, "dist_foot_force",
        reinterpret_cast<unsigned char*>(_dist_foot_force));
    _logIds[24] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 3, module, "dist_body_force",
        reinterpret_cast<unsigned char*>(_dist_body_force));
    _logIds[25] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, module, "dist_joint_acc",
        reinterpret_cast<unsigned char*>(_dist_joint_acc));
  }
}

void MdlWBIC::_updateLogs() {
  if (!_logserver) return;

  for (int i = 0; i < 4; ++i) {
    _contact_est[i] = _wbcData.contact_state[i];
  }

  for (int leg = 0; leg < 4; ++leg) {
    for (int i = 0; i < 3; ++i) {
      int idx = 3 * leg + i;
      _fr_des[idx] = _wbcData.Fr_des[leg][i];
      _foot_pos_cmd[idx] = _wbcData.pFoot_des[leg][i];
      _foot_vel_cmd[idx] = _wbcData.vFoot_des[leg][i];
      _foot_acc_cmd[idx] = _wbcData.aFoot_des[leg][i];
    }
  }

  if (!_has_valid_output) {
    std::fill(std::begin(_fr), std::end(_fr), 0.0f);
  }

  Vec3<float> rpy = _wbcData.pBody_RPY_des;
  Quat<float> quat_cmd = core::quatFromRpy<float>(rpy);
  _body_ori_cmd[0] = quat_cmd[0];
  _body_ori_cmd[1] = quat_cmd[1];
  _body_ori_cmd[2] = quat_cmd[2];
  _body_ori_cmd[3] = quat_cmd[3];

  _body_pos_cmd[0] = _wbcData.pBody_des[0];
  _body_pos_cmd[1] = _wbcData.pBody_des[1];
  _body_pos_cmd[2] = _wbcData.pBody_des[2];
  _body_vel_cmd[0] = _wbcData.vBody_des[0];
  _body_vel_cmd[1] = _wbcData.vBody_des[1];
  _body_vel_cmd[2] = _wbcData.vBody_des[2];
  _body_ang_vel_cmd[0] = _wbcData.vBody_Ori_des[0];
  _body_ang_vel_cmd[1] = _wbcData.vBody_Ori_des[1];
  _body_ang_vel_cmd[2] = _wbcData.vBody_Ori_des[2];

  {
    const auto& se = _last_state;
    _body_pos[0] = se.position[0];
    _body_pos[1] = se.position[1];
    _body_pos[2] = se.position[2];
    _body_ang_vel[0] = se.omegaBody[0];
    _body_ang_vel[1] = se.omegaBody[1];
    _body_ang_vel[2] = se.omegaBody[2];
    _body_ori[0] = se.orientation[0];
    _body_ori[1] = se.orientation[1];
    _body_ori[2] = se.orientation[2];
    _body_ori[3] = se.orientation[3];

    Mat3<float> rot = core::rotationFromQuat<float>(se.orientation.normalized());
    Vec3<float> global_body_vel = rot.transpose() * se.vBody;
    _body_vel[0] = global_body_vel[0];
    _body_vel[1] = global_body_vel[1];
    _body_vel[2] = global_body_vel[2];
  }

  if (_last_leg_controller) {
    for (int leg = 0; leg < 4; ++leg) {
      for (int i = 0; i < 3; ++i) {
        int idx = 3 * leg + i;
        _foot_local_pos[idx] = _last_leg_controller->datas[leg].p[i];
        _foot_local_vel[idx] = _last_leg_controller->datas[leg].v[i];
      }
    }
  }
}

// The joint targets are logged as solved, before the knee floor.
void MdlWBIC::_logSolution(const core::RobotState<float>& state,
                           const core::Dynamics<float>& dynamics,
                           const core::WholeBodyOutput<float>& output) {
  for (int leg = 0; leg < 4; ++leg) {
    std::copy_n(dynamics.foot_position[leg].data(), 3, _foot_pos + 3 * leg);
    std::copy_n(dynamics.foot_velocity[leg].data(), 3, _foot_vel + 3 * leg);
    std::copy_n(output.foot_force[leg].data(), 3, _fr + 3 * leg);
  }
  std::copy_n(output.q_des.data(), 12, _jpos_cmd);
  std::copy_n(output.qd_des.data(), 12, _jvel_cmd);
  std::copy_n(output.qdd.data() + 6, 12, _jacc_cmd);
  std::copy_n(state.q.data(), 12, _jpos);
  std::copy_n(state.qd.data(), 12, _jvel);
}

}  // namespace quadruped
