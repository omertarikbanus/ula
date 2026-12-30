/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLWBIC_HH
#define QUADRUPED_MDLWBIC_HH

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>

#include "control/ControlParams.hh"
#include "control/LocomotionCtrlData.hh"
#include "control/core/dynamics.hh"
#include "control/core/force_observer.hh"
#include "control/core/whole_body.hh"
#include "controllers/LegController.h"
#include "estimators/DisturbanceEstimator.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define WBICMODULE_NAME "MdlWBIC"

class MdlControlParams;
class MdlLegController;
class MdlStateEstimator;

class MdlWBIC : public rtcore::Module {
 public:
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
  // False without a command or when the solve failed: the leg controller then
  // sends zero commands.
  bool hasValidCommand() const { return _has_valid_output; }

  // Disturbance-estimator outputs (zeros unless [state_estimator]
  // contact_consistent_estimator_enable). World frame, N or N*m, controller leg
  // order, as of the last tick that ran the estimator. The forces are zero if
  // the robot's state or a joint torque was not finite in that tick.
  // Ground force on each foot, from the stacked solve.
  std::array<float, 12> distFootForce() const { return _toArray(_dist_foot_force); }
  // External force on the body, mean of the last 0.3 s.
  std::array<float, 3> distBodyForce() const { return _toArray(_dist_body_force); }
  // Ground force on each foot from that leg's rows alone: solves
  // J_i^T f_i = tau_d[6+3i : 9+3i]. Non-finite values are 0, then each
  // component is clamped to +-kForceClampN.
  std::array<float, 12> distLegForce() const { return _toArray(_dist_leg_force); }
  // The foot force the controller acts on: distLegForce(), or distFootForce()
  // with [state_estimator] foot_force_source = "foot_body".
  std::array<float, 12> footForce() const {
    return _foot_body_force ? distFootForce() : distLegForce();
  }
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
  void _findModules();
  void _loadModel();
  void _run(const MIT_UserParameters& params);
  void _writeLegCommands(const MIT_UserParameters& params,
                         const ula::core::WholeBodyOutput<float>& output);
  // `dynamics` is null if they could not be computed.
  void _estimateForces(const ula::core::RobotState<float>& state,
                       const ula::core::Dynamics<float>* dynamics,
                       const Vec4<float>& contact_state);
  void _zeroForces();
  void _registerLogs();
  void _updateLogs();
  void _logSolution(const ula::core::RobotState<float>& state,
                    const ula::core::Dynamics<float>& dynamics,
                    const ula::core::WholeBodyOutput<float>& output);

  ::LegController<float>* _last_leg_controller = nullptr;
  MdlControlParams* _control_params = nullptr;
  MdlLegController* _leg_controller_module = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;
  StateEstimate<float> _last_state{};
  std::optional<ula::core::RobotModel<float>> _model;
  ula::core::ForceObserverState<float> _observer;
  ula::core::DisturbanceEstimator<float> _disturbance;
  LocomotionCtrlData<float> _wbcData{};
  bool _has_command = false;
  float _floating_base_weight = 250.0f;
  bool _has_valid_output = false;
  Vec4<float> _prev_contact_state = Vec4<float>::Ones();
  // [state_estimator] contact_consistent_estimator_enable: estimates the
  // external forces after each solve.
  bool _disturbance_enable = false;
  // [state_estimator] contact_consistent_stacked_solve_enable: when false, only
  // the momentum observer and the per-leg forces run; the foot and body forces
  // and the joint accelerations stay zero.
  bool _disturbance_stacked_solve = true;
  float _disturbance_cut_off_freq = 500.0f;  // rad/s
  // [state_estimator] foot_force_source is "foot_body"; turns the stacked solve
  // on.
  bool _foot_body_force = false;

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
  float _foot_pos[12] = {};
  float _foot_vel[12] = {};
  float _foot_local_pos[12] = {};
  float _foot_local_vel[12] = {};
  float _jpos_cmd[12] = {};
  float _jvel_cmd[12] = {};
  float _jacc_cmd[12] = {};
  float _jpos[12] = {};
  float _jvel[12] = {};
  float _dist_foot_force[12] = {};  // ground on foot, N, world frame
  float _dist_body_force[3] = {};   // external force on the body, N
  float _dist_joint_acc[12] = {};   // rad/s^2
  float _dist_leg_force[12] = {};   // ground on foot from the leg rows, N, world frame
  float _measured_torque[12] = {};  // N*m
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLWBIC_HH
