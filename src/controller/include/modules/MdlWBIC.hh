/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLWBIC_HH
#define QUADRUPED_MDLWBIC_HH

#include <memory>

#include "estimators/StateEstimatorTypes.hh"
#include "controllers/wbc/WBC_Ctrl/LocomotionCtrl/LocomotionCtrl.hpp"
#include "control/ControlMessages.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define WBICMODULE_NAME "MdlWBIC"

class MdlControlParams;
class MdlLegController;
class MdlStateEstimator;

class MdlWBIC : public rtcore::Module {
 public:
  struct WBICResult {
    Vec12<float> tau_ff = Vec12<float>::Zero();
    Vec12<float> q_des = Vec12<float>::Zero();
    Vec12<float> qd_des = Vec12<float>::Zero();
    Vec12<float> qdd_des = Vec12<float>::Zero();
  };

  MdlWBIC();
  ~MdlWBIC() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  void setCommand(const LocomotionCtrlData<float>& command);
  void clearCommand();
  void setFloatingBaseWeight(float weight);
  const WBICResult& getResult() const { return _result; }
  LocomotionCtrlData<float>* wbcData() { return &_wbcData; }
  bool hasValidCommand() const { return _has_valid_output; }

 private:
  void _ensureWbc();
  void _clearWbcData();
  void _restoreCartesianCommands(Vec3<float> vdes[4], Mat3<float> kd[4]);
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogs();
  void _updateResult();
  void _copyLegCommand(LegCommand& out) const;
  void _alignSwingStartWithCurrentFoot(LocomotionCtrlData<float>& command,
                                       const StateEstimate<float>& state);

  ::LegController<float>* _last_leg_controller = nullptr;
  MdlControlParams* _control_params = nullptr;
  MdlLegController* _leg_controller_module = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;
  StateEstimate<float> _last_state{};
  std::unique_ptr<LocomotionCtrl<float>> _wbcCtrl;
  LocomotionCtrlData<float> _wbcData{};
  WBICResult _result{};
  LegCommand _last_command{};
  bool _has_command = false;
  float _floating_base_weight = 250.0f;
  bool _has_valid_output = false;
  Vec4<float> _prev_contact_state = Vec4<float>::Ones();

  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[26] = {};
  float _contact_est[4] = {};
  float _fr_des[12] = {};
  float _fr[12] = {};
  float _body_ori_cmd[4] = {};
  float _body_pos_cmd[3] = {};
  float _body_vel_cmd[3] = {};
  float _body_ang_vel_cmd[3] = {};
  float _body_pos[3] = {};
  float _body_vel[3] = {};
  float _body_ori[4] = {};
  float _body_ang_vel[3] = {};
  float _foot_pos_cmd[12] = {};
  float _foot_vel_cmd[12] = {};
  float _foot_acc_cmd[12] = {};
  float _foot_acc_numeric[12] = {};
  float _foot_pos[12] = {};
  float _foot_vel[12] = {};
  float _foot_local_pos[12] = {};
  float _foot_local_vel[12] = {};
  float _jpos_cmd[12] = {};
  float _jvel_cmd[12] = {};
  float _jacc_cmd[12] = {};
  float _jpos[12] = {};
  float _jvel[12] = {};
  float _vision_loc[3] = {};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLWBIC_HH
