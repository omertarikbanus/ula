/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLWBIC_HH
#define QUADRUPED_MDLWBIC_HH

#include <algorithm>
#include <array>
#include <cstddef>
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

  // Disturbance-estimator outputs (zeros unless [state_estimator]
  // contact_consistent_estimator_enable). World frame, N or N*m, controller leg
  // order, as of the last tick that ran the estimator.
  // Ground force on each foot, from the stacked solve.
  std::array<float, 12> distFootForce() const { return _toArray(_dist_foot_force); }
  // External force on the body, mean of the last 0.3 s.
  std::array<float, 3> distBodyForce() const { return _toArray(_dist_body_force); }
  // Ground force on each foot from that leg's rows alone: solves
  // J_i^T f_i = tau_d[6+3i : 9+3i]. Non-finite values are 0, then each
  // component is clamped to +-kForceClampN.
  std::array<float, 12> distLegForce() const { return _toArray(_dist_leg_force); }
  // Joint torque the estimator was fed, motor axis order (3 * leg + joint).
  std::array<float, 12> measuredTorque() const { return _toArray(_measured_torque); }
  // Bound on every force the observation carries.
  static constexpr float kForceClampN = 500.0f;

 private:
  template <std::size_t N>
  static std::array<float, N> _toArray(const float (&src)[N]) {
    std::array<float, N> out;
    std::copy(src, src + N, out.begin());
    return out;
  }
  void _updateLegForces();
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
  void _updateDisturbanceEstimate();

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
  // [state_estimator] contact_consistent_estimator_enable: runs
  // WBIC::_GetDisturbance after each WBC solve; log-only.
  bool _disturbance_enable = false;
  // [state_estimator] contact_consistent_stacked_solve_enable: when false, only
  // the momentum observer (tau_del) and per-leg force solve run; foot/body/qdd
  // getters remain zero.
  bool _disturbance_stacked_solve = true;
  float _disturbance_cut_off_freq = 500.0f;  // rad/s

  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[28] = {};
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
  float _dist_foot_force[12] = {};  // ground on foot, N, world frame
  float _dist_body_force[3] = {};   // external force on the body, N
  float _dist_joint_acc[12] = {};   // rad/s^2
  float _dist_leg_force[12] = {};   // ground on foot from the leg rows, N, world frame
  float _measured_torque[12] = {};  // N*m
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLWBIC_HH
