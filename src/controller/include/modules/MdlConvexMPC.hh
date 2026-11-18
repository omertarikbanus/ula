/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLCONVEXMPC_HH
#define QUADRUPED_MDLCONVEXMPC_HH

#include <memory>

#include "controllers/mpc/convex/ConvexMPCLocomotion.h"
#include "control/LocomotionCtrlData.hh"
#include "control/ControlMessages.hh"
#include "control/ControlParams.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define MPCMODULE_NAME "MdlConvexMPC"

class MdlControlParams;
class MdlStateEstimator;
class MdlDesiredState;
class MdlLegController;

class MdlConvexMPC : public rtcore::Module {
 public:
  MdlConvexMPC();
  ~MdlConvexMPC() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  LocomotionCtrlData<float>* mpcOutput() { return &_mpcOutput; }
  const LocomotionCtrlData<float>& mpcOutput() const { return _mpcOutput; }
  const LocomotionCtrlData<float>& output() const { return _mpcOutput; }
  bool hasOutput() const { return _has_output; }
  // Full-cycle phase of the running gait; zero when no gait is active.
  float gaitPhase() const {
    return _convexMPC ? _convexMPC->gait_phase : 0.f;
  }
  const HealthStatus& mpcHealth() const { return _health; }

 private:
  void _ensureConvexMPC(const RobotControlParameters& control_params,
                        MIT_UserParameters& user_params);
  void _copyOutput();
  void _clearOutput();
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers(int mode, bool ran_mpc);

  std::unique_ptr<ConvexMPCLocomotion> _convexMPC;
  LocomotionCtrlData<float> _mpcOutput{};
  bool _has_output = false;
  HealthStatus _health{};
  RobotControlParameters _control_params_cache{};
  MIT_UserParameters _user_params_cache{};

  class MdlControlParams* _control_params_module = nullptr;
  class MdlStateEstimator* _state_estimator = nullptr;
  class MdlDesiredState* _desired_state = nullptr;
  class MdlLegController* _leg_controller_module = nullptr;

  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[15] = {};
  int _log_run = 0;
  int _log_control_mode = -1;
  float _log_body_pos_cmd[3] = {};
  float _log_body_vel_cmd[3] = {};
  float _log_body_acc_cmd[3] = {};
  float _log_body_rpy_cmd[3] = {};
  float _log_body_avel_cmd[3] = {};
  float _log_foot_pos_cmd[12] = {};
  float _log_foot_vel_cmd[12] = {};
  float _log_foot_acc_cmd[12] = {};
  float _log_foot_final_pos[12] = {};
  float _log_fr_des[12] = {};
  float _log_contact[4] = {};
  float _log_solve_ms = 0.f;
  float _log_solution_age_ms = 0.f;
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLCONVEXMPC_HH
