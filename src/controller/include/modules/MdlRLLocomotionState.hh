/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLRLLOCOMOTIONSTATE_HH
#define QUADRUPED_MDLRLLOCOMOTIONSTATE_HH

#include "rtcore/Module.hh"
#include "rtcore/LogServer.hh"
#include "control/ControlMessages.hh"
#include "control/LocomotionCtrlData.hh"

namespace quadruped {

#define RLLOCOMOTIONSTATE_NAME "MdlRLLocomotionState"

class MdlControlParams;
class MdlCtGaitScheduler;
class MdlFootstepPlanner;
class MdlStateEstimator;
class MdlWBIC;

class MdlRLLocomotionState : public rtcore::Module {
 public:
  MdlRLLocomotionState();
  ~MdlRLLocomotionState() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  void setDesiredVelocity(const RlDesiredVelocity& desired);
  void setFootForces(const FootForceTargets& forces);
  void resetState();

 private:
  void resolveModules_();
  float loadFloatingBaseWeight_();
  void _registerLogs();
  void _unregisterLogs();

  bool _initialized = false;
  bool _configured_weight = false;
  // WBIC QP cost on relaxing floating-base acceleration, against _W_rf = 1 on
  // deviating from Fr_des. At 1000 the QP sacrifices the commanded foot forces
  // entirely to hold base acceleration, which measures as a gain of 0.02 from
  // the RL policy's vertical force command to the realised force -- so that
  // action head gets no gradient and never trains. Defaults to the shared
  // MIT_UserParameters::floating_base_weight (50); loadFloatingBaseWeight_()
  // still honours an explicit [rl_command_source] override.
  float _floating_base_weight = 50.0f;
  Vec3<float> _v_body_des = Vec3<float>::Zero();
  Vec3<float> _world_position_desired = Vec3<float>::Zero();

  MdlControlParams* _control_params = nullptr;
  MdlCtGaitScheduler* _gait_scheduler = nullptr;
  MdlFootstepPlanner* _footstep_planner = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;
  MdlWBIC* _wbic = nullptr;

  RlDesiredVelocity _desired{};
  bool _has_desired = false;
  FootForceTargets _foot_forces{};
  bool _has_forces = false;

  // Commanded body pose actually sent to WBIC (cmd.pBody_des / pBody_RPY_des
  // in update()), logged the same way MdlConvexMPC logs mpc_body_pos_cmd /
  // mpc_body_rpy_cmd so both controllers' tracking error can be computed the
  // same way. Roll/pitch are hardcoded to 0 today (see update()) but are
  // logged in full rather than just yaw, so a future policy or WBIC change
  // that commands nonzero roll/pitch doesn't silently go unmeasured.
  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[2] = {};
  float _log_body_pos_cmd[3] = {};
  float _log_body_rpy_cmd[3] = {};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLRLLOCOMOTIONSTATE_HH
