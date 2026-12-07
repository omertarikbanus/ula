/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlWBIC.hh"

#include <algorithm>
#include <cmath>

#include "math/orientation_tools.h"
#include "modules/MdlControlParams.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlStateEstimator.hh"
#include "hardware/MotorHW.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

MdlWBIC::MdlWBIC() : Module(WBICMODULE_NAME, 0, MULTI_USER) {}

void MdlWBIC::init() {
  _clearWbcData();
  _has_command = false;
  _last_command.reset();
  _has_valid_output = false;
  _prev_contact_state = Vec4<float>::Ones();
  _disturbance_enable = false;
  _disturbance_stacked_solve = true;
  _disturbance_cut_off_freq = 500.0f;
  std::fill(std::begin(_dist_foot_force), std::end(_dist_foot_force), 0.0f);
  std::fill(std::begin(_dist_body_force), std::end(_dist_body_force), 0.0f);
  std::fill(std::begin(_dist_joint_acc), std::end(_dist_joint_acc), 0.0f);
  std::fill(std::begin(_dist_leg_force), std::end(_dist_leg_force), 0.0f);
  std::fill(std::begin(_measured_torque), std::end(_measured_torque), 0.0f);

  rtcore::ConfigTable se_config;
  if (_mgr && _mgr->getConfigTable("state_estimator", se_config)) {
    _disturbance_enable =
        se_config.getBool("contact_consistent_estimator_enable", false);
    _disturbance_stacked_solve =
        se_config.getBool("contact_consistent_stacked_solve_enable", true);
    _disturbance_cut_off_freq = static_cast<float>(se_config.getDouble(
        "contact_consistent_cut_off_freq", _disturbance_cut_off_freq));
  }

  _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  _registerLogs();
  if (_mgr) {
    _control_params = dynamic_cast<MdlControlParams*>(
        _mgr->findModule(CONTROL_PARAMS_NAME, 0));
    _leg_controller_module = dynamic_cast<MdlLegController*>(
        _mgr->findModule(LEGCONTROLLER_NAME, 0));
    _state_estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
}

void MdlWBIC::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
  _wbcCtrl.reset();
}

void MdlWBIC::activate() {
  _ensureWbc();
  clearCommand();
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
    _registerLogs();
  }
  if (_mgr) {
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
  _prev_contact_state = Vec4<float>::Ones();
}

void MdlWBIC::deactivate() {
  clearCommand();
}

void MdlWBIC::update() {
  if (!_wbcCtrl) {
    _ensureWbc();
  }
  if (_mgr) {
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
  if (_leg_controller_module) {
    _last_leg_controller = _leg_controller_module->legController();
  }

  if (!_wbcCtrl || !_last_leg_controller) {
    _updateLogs();
    _has_command = false;
    _has_valid_output = false;
    return;
  }

  StateEstimate<float> state{};
  MIT_UserParameters user_params{};
  LocomotionCtrlData<float> command{};

  const bool have_state =
      _state_estimator ? (state = _state_estimator->getCheetahStateEstimate(),
                          true)
                       : false;
  bool have_user = false;
  if (_control_params) {
    const auto* params = _control_params->userParams();
    if (params) {
      user_params = *params;
      have_user = true;
    }
  }
  const bool have_command = _has_command;

  if (_has_command) {
    command = _wbcData;
    if (have_state) {
      _alignSwingStartWithCurrentFoot(command, state);
    } else {
      _prev_contact_state = command.contact_state;
    }
  } else {
    _clearWbcData();
  }

  if (have_state) {
    _last_state = state;
  }

  const bool ready = _wbcCtrl && _last_leg_controller && have_state &&
                     have_user && have_command;

  if (ready) {
    Vec3<float> vdes_backup[4];
    Mat3<float> kd_backup[4];
    for (int leg_idx = 0; leg_idx < 4; ++leg_idx) {
      vdes_backup[leg_idx] = _last_leg_controller->commands[leg_idx].vDes;
      kd_backup[leg_idx] = _last_leg_controller->commands[leg_idx].kdCartesian;
    }

    _wbcCtrl->run(&command, state, _last_leg_controller, &user_params);
    _restoreCartesianCommands(vdes_backup, kd_backup);
    _updateResult();
    if (_disturbance_enable) _updateDisturbanceEstimate();

    _has_valid_output = true;
  } else {
    _has_valid_output = false;
  }

  _updateLogs();
  _has_command = false;
}

void MdlWBIC::_alignSwingStartWithCurrentFoot(
    LocomotionCtrlData<float>& command, const StateEstimate<float>& state) {
  if (!_last_leg_controller || !_leg_controller_module) {
    _prev_contact_state = command.contact_state;
    return;
  }
  auto* quad = _leg_controller_module->quadruped();
  if (!quad) {
    _prev_contact_state = command.contact_state;
    return;
  }

  for (int leg = 0; leg < 4; ++leg) {
    const bool was_contact = _prev_contact_state[leg] > 0.5f;
    const bool now_contact = command.contact_state[leg] > 0.5f;
    if (!(was_contact && !now_contact)) continue;

    const Vec3<float> foot_world =
        state.position + state.rBody.transpose() *
                             (quad->getHipLocation(leg) +
                              _last_leg_controller->datas[leg].p);
    command.pFoot_des[leg] = foot_world;
    command.vFoot_des[leg].setZero();
    command.aFoot_des[leg].setZero();
  }

  _prev_contact_state = command.contact_state;
}

void MdlWBIC::_updateDisturbanceEstimate() {
  MotorHW* motorhw = MotorHW::instance();
  if (!motorhw || !_control_params || !_control_params->controlParams()) return;
  // Measured joint torque, as the original used on hardware.
  DVec<float> tau = DVec<float>::Zero(12);
  for (int axis = 0; axis < 12; ++axis) {
    MotorHW::state_t joint{};
    motorhw->getState(axis, joint);
    tau[axis] = static_cast<float>(joint.tau);
    _measured_torque[axis] = tau[axis];
  }
  const float dt =
      static_cast<float>(_control_params->controlParams()->controller_dt);
  _wbcCtrl->setDisturbanceCutOffFreq(_disturbance_cut_off_freq);
  const DVec<float> est =
      _wbcCtrl->estimateDisturbance(tau, dt, _disturbance_stacked_solve);
  if (_disturbance_stacked_solve) {
    const DVec<float> qdd = _wbcCtrl->disturbanceJointAcc();
    for (int i = 0; i < 12; ++i) {
      _dist_foot_force[i] = est[i];
      _dist_joint_acc[i] = qdd[i];
    }
    for (int i = 0; i < 3; ++i) _dist_body_force[i] = est[12 + i];
  }
  _updateLegForces();
}

// Foot i's contact Jacobian is non-zero only in the base columns and leg i's
// three joint columns, so tau_d[6+3i : 9+3i] = J_i^T f_i with f_i the ground's
// force on the foot (world frame). Uses neither the contact schedule nor the
// stacked solve.
void MdlWBIC::_updateLegForces() {
  const DVec<float>& tau_d = _wbcCtrl->disturbanceTorque();
  if (tau_d.size() < 18) return;
  const auto& model = _wbcCtrl->getModel();
  for (int leg = 0; leg < 4; ++leg) {
    const Mat3<float> jac =
        model._Jc[model._footIndicesGC[leg]].block(0, 6 + 3 * leg, 3, 3);
    const Vec3<float> f =
        jac.transpose().partialPivLu().solve(tau_d.segment<3>(6 + 3 * leg));
    for (int i = 0; i < 3; ++i) {
      _dist_leg_force[3 * leg + i] =
          std::isfinite(f[i])
              ? std::clamp(f[i], -kForceClampN, kForceClampN)
              : 0.0f;
    }
  }
}

void MdlWBIC::setCommand(const LocomotionCtrlData<float>& command) {
  _wbcData = command;
  _has_command = true;
}

void MdlWBIC::clearCommand() {
  _clearWbcData();
  _result = WBICResult{};
  _last_command.reset();
  _has_command = false;
  _has_valid_output = false;
  _prev_contact_state = Vec4<float>::Ones();
}

void MdlWBIC::setFloatingBaseWeight(float weight) {
  _floating_base_weight = weight;
  if (_wbcCtrl) {
    _wbcCtrl->setFloatingBaseWeight(weight);
  }
}

void MdlWBIC::_ensureWbc() {
  if (_wbcCtrl) return;
  Quadruped<float>* quad = nullptr;
  if (_leg_controller_module) {
    quad = _leg_controller_module->quadruped();
  }
  if (!quad) {
    return;
  }
  _wbcCtrl = std::make_unique<LocomotionCtrl<float>>(quad->buildModel());
  _wbcCtrl->setFloatingBaseWeight(_floating_base_weight);
}

void MdlWBIC::_clearWbcData() {
  _wbcData.pBody_des.setZero();
  _wbcData.vBody_des.setZero();
  _wbcData.aBody_des.setZero();
  _wbcData.pBody_RPY_des.setZero();
  _wbcData.vBody_Ori_des.setZero();

  for (int i = 0; i < 4; ++i) {
    _wbcData.pFoot_des[i].setZero();
    _wbcData.vFoot_des[i].setZero();
    _wbcData.aFoot_des[i].setZero();
    _wbcData.Fr_des[i].setZero();
    _wbcData.Fr_se[i].setZero();
    _wbcData.contact_state[i] = 0.0f;
  }
}

void MdlWBIC::_restoreCartesianCommands(Vec3<float> vdes[4], Mat3<float> kd[4]) {
  if (!_last_leg_controller) return;
  for (int leg = 0; leg < 4; ++leg) {
    _last_leg_controller->commands[leg].vDes = vdes[leg];
    _last_leg_controller->commands[leg].kdCartesian = kd[leg];
  }
}

void MdlWBIC::_copyLegCommand(LegCommand& out) const {
  if (!_last_leg_controller) {
    out.reset();
    return;
  }
  for (int leg = 0; leg < 4; ++leg) {
    out.commands[leg] = _last_leg_controller->commands[leg];
  }
}

void MdlWBIC::_updateResult() {
  _result.tau_ff.setZero();
  _result.q_des.setZero();
  _result.qd_des.setZero();
  _result.qdd_des.setZero();

  if (_last_leg_controller) {
    for (int leg = 0; leg < 4; ++leg) {
      for (int i = 0; i < 3; ++i) {
        const int idx = 3 * leg + i;
        const auto& cmd = _last_leg_controller->commands[leg];
        _result.tau_ff[idx] = cmd.tauFeedForward[i];
        _result.q_des[idx] = cmd.qDes[i];
        _result.qd_des[idx] = cmd.qdDes[i];
      }
    }
  }

  const auto* wbic_data = _wbcCtrl ? _wbcCtrl->getWBICData() : nullptr;
  if (wbic_data && wbic_data->_qddot.size() >= 18) {
    for (int i = 0; i < 12; ++i) {
      _result.qdd_des[i] = static_cast<float>(wbic_data->_qddot[i + 6]);
    }
  }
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
  _logIds[14] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_acc_numeric",
                                        reinterpret_cast<unsigned char*>(_foot_acc_numeric));
  _logIds[15] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_pos",
                                        reinterpret_cast<unsigned char*>(_foot_pos));
  _logIds[16] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_vel",
                                        reinterpret_cast<unsigned char*>(_foot_vel));
  _logIds[17] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_local_pos",
                                        reinterpret_cast<unsigned char*>(_foot_local_pos));
  _logIds[18] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_foot_local_vel",
                                        reinterpret_cast<unsigned char*>(_foot_local_vel));
  _logIds[19] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jpos_cmd",
                                        reinterpret_cast<unsigned char*>(_jpos_cmd));
  _logIds[20] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jvel_cmd",
                                        reinterpret_cast<unsigned char*>(_jvel_cmd));
  _logIds[21] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jacc_cmd",
                                        reinterpret_cast<unsigned char*>(_jacc_cmd));
  _logIds[22] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jpos",
                                        reinterpret_cast<unsigned char*>(_jpos));
  _logIds[23] = _logserver->registerVar(rtcore::LOG_FLOAT, 12, module, "wbc_jvel",
                                        reinterpret_cast<unsigned char*>(_jvel));
  _logIds[24] = _logserver->registerVar(rtcore::LOG_FLOAT, 3, module, "wbc_vision_loc",
                                        reinterpret_cast<unsigned char*>(_vision_loc));
  if (_disturbance_enable) {
    _logIds[25] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, module, "dist_foot_force",
        reinterpret_cast<unsigned char*>(_dist_foot_force));
    _logIds[26] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 3, module, "dist_body_force",
        reinterpret_cast<unsigned char*>(_dist_body_force));
    _logIds[27] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, module, "dist_joint_acc",
        reinterpret_cast<unsigned char*>(_dist_joint_acc));
  }
}

void MdlWBIC::_unregisterLogs() {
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

  std::fill(std::begin(_fr), std::end(_fr), 0.0f);
  const auto* wbic_data = _wbcCtrl ? _wbcCtrl->getWBICData() : nullptr;
  if (wbic_data && wbic_data->_Fr.size() > 0) {
    int src_idx = 0;
    for (int leg = 0; leg < 4; ++leg) {
      if (_wbcData.contact_state[leg] > 0.0f) {
        if (src_idx + 2 < static_cast<int>(wbic_data->_Fr.size())) {
          const int dst = 3 * leg;
          _fr[dst] = static_cast<float>(wbic_data->_Fr[src_idx]);
          _fr[dst + 1] = static_cast<float>(wbic_data->_Fr[src_idx + 1]);
          _fr[dst + 2] = static_cast<float>(wbic_data->_Fr[src_idx + 2]);
        }
        src_idx += 3;
      }
    }
  }

  Vec3<float> rpy = _wbcData.pBody_RPY_des;
  Quat<float> quat_cmd = ori::rpyToQuat(rpy);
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

    Mat3<float> rot = ori::quaternionToRotationMatrix(se.orientation);
    Vec3<float> global_body_vel = rot.transpose() * se.vBody;
    _body_vel[0] = global_body_vel[0];
    _body_vel[1] = global_body_vel[1];
    _body_vel[2] = global_body_vel[2];
  }

  const auto* model = _wbcCtrl ? &_wbcCtrl->getModel() : nullptr;
  if (model && model->_pGC.size() > linkID::HL) {
    for (int i = 0; i < 3; ++i) {
      _foot_pos[i] = model->_pGC[linkID::FR][i];
      _foot_vel[i] = model->_vGC[linkID::FR][i];
      _foot_pos[i + 3] = model->_pGC[linkID::FL][i];
      _foot_vel[i + 3] = model->_vGC[linkID::FL][i];
      _foot_pos[i + 6] = model->_pGC[linkID::HR][i];
      _foot_vel[i + 6] = model->_vGC[linkID::HR][i];
      _foot_pos[i + 9] = model->_pGC[linkID::HL][i];
      _foot_vel[i + 9] = model->_vGC[linkID::HL][i];
    }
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

  if (_wbcCtrl) {
    const auto& q_des = _wbcCtrl->getDesJpos();
    const auto& qd_des = _wbcCtrl->getDesJvel();
    const auto& state = _wbcCtrl->getState();
    for (int i = 0; i < 12; ++i) {
      _jpos_cmd[i] = static_cast<float>(q_des[i]);
      _jvel_cmd[i] = static_cast<float>(qd_des[i]);
      _jpos[i] = static_cast<float>(state.q[i]);
      _jvel[i] = static_cast<float>(state.qd[i]);
    }

    if (wbic_data && wbic_data->_qddot.size() >= 18) {
      for (int i = 0; i < 12; ++i) {
        _jacc_cmd[i] = static_cast<float>(wbic_data->_qddot[i + 6]);
      }
    }
  }
}

}  // namespace quadruped
