/* 
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 * 
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
*/

#ifndef SUPERVISOR_STATES_HH
#define SUPERVISOR_STATES_HH

#include <memory>
#include <string>

#include "control/ControlParams.hh"
#include "control/ControlMessages.hh"
#include "control/LocomotionCtrlData.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "parameters/MIT_UserParameters.h"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

enum class SupervisorStateName {
  PASSIVE,
  STAND_UP,
  BALANCE_STAND,
  LOCOMOTION,
  RL_LOCOMOTION,
};

class MdlControlParams;
class MdlDesiredState;
class MdlStateEstimator;
class MdlLegController;
class MdlConvexMPC;
class MdlWBIC;
class MdlStandUp;

class SupervisorState {
 public:
  SupervisorState(SupervisorStateName name, const std::string& label)
      : _name(name), _label(label) {}
  virtual ~SupervisorState() = default;

  SupervisorStateName name() const { return _name; }
  const std::string& label() const { return _label; }

  virtual void onEnter() {}
  virtual void run() {}
  virtual SupervisorStateName checkTransition() {
    if (_auto_transitions) {
      return _name;
    }
    return _has_control_params ? modeToState(_control_mode) : _name;
  }
  virtual void onExit() {}

  virtual bool useMpc() const { return false; }
  virtual bool useRLLocomotion() const { return false; }
  virtual bool useWbc() const { return false; }
  virtual bool useStandUp() const { return false; }

  void setModules(MdlControlParams* control_params, MdlDesiredState* desired_state,
                  MdlStateEstimator* state_estimator,
                  MdlLegController* leg_controller,
                  MdlConvexMPC* convex_mpc, MdlWBIC* wbic,
                  MdlStandUp* standup);
  void setTiming(double time, bool auto_transitions, double auto_standup_time,
                 double auto_balance_time, double auto_locomotion_time);
  void refreshInputs();

  static SupervisorStateName modeToState(ControlMode mode);
  static ControlMode stateToMode(SupervisorStateName name);

 private:
  SupervisorStateName _name;
  std::string _label;

 protected:
  float floatingBaseWeight_() const;

  MdlControlParams* _control_params_module = nullptr;
  MdlDesiredState* _desired_state_module = nullptr;
  MdlStateEstimator* _state_estimator_module = nullptr;
  MdlLegController* _leg_controller_module = nullptr;
  MdlConvexMPC* _convex_mpc_module = nullptr;
  MdlWBIC* _wbic_module = nullptr;
  MdlStandUp* _standup_module = nullptr;

  ::LegController<float>* _leg_controller = nullptr;
  ::Quadruped<float>* _quadruped = nullptr;

  ControlMode _control_mode = ControlMode::kInvalid;
  RobotControlParameters _control_params{};
  MIT_UserParameters _user_params{};
  DesiredCommand _desired{};
  StateEstimate<float> _state_est{};
  bool _has_control_params = false;
  bool _has_user_params = false;
  bool _has_desired = false;
  bool _has_state = false;

  double _time = 0.0;
  bool _auto_transitions = true;
  double _auto_standup_time = 2.0;
  double _auto_balance_time = 8.0;
  double _auto_locomotion_time = 10.0;
};

class PassiveState final : public SupervisorState {
 public:
  PassiveState() : SupervisorState(SupervisorStateName::PASSIVE, "PASSIVE") {}

  void onEnter() override;
  SupervisorStateName checkTransition() override;
};

class StandUpState final : public SupervisorState {
 public:
  StandUpState() : SupervisorState(SupervisorStateName::STAND_UP, "STAND_UP") {}
  bool useStandUp() const override { return true; }

  void onEnter() override;
  SupervisorStateName checkTransition() override;
};

class BalanceStandState final : public SupervisorState {
 public:
  BalanceStandState()
      : SupervisorState(SupervisorStateName::BALANCE_STAND, "BALANCE_STAND") {}
  bool useWbc() const override { return true; }

  void onEnter() override;
  void run() override;
  SupervisorStateName checkTransition() override;
  void onExit() override;

 private:
  void _resetState();

  bool _balance_initialized = false;
  Vec3<float> _ini_body_pos = Vec3<float>::Zero();
  Vec3<float> _ini_body_ori_rpy = Vec3<float>::Zero();
  float _last_height_command = 0.0f;
  float _body_weight = 0.0f;
};

class LocomotionState final : public SupervisorState {
 public:
  LocomotionState()
      : SupervisorState(SupervisorStateName::LOCOMOTION, "LOCOMOTION") {}
  bool useMpc() const override { return true; }
  bool useWbc() const override { return true; }

  void onEnter() override;
  void run() override;
  SupervisorStateName checkTransition() override;

 private:
  bool locomotionSafe() const;
  void resetMpcCache_();

  LocomotionCtrlData<float> _last_mpc_cmd{};
  bool _have_mpc_cmd = false;
  double _last_mpc_time = 0.0;
};

class RLLocomotionState final : public SupervisorState {
 public:
  RLLocomotionState()
      : SupervisorState(SupervisorStateName::RL_LOCOMOTION, "RL_LOCOMOTION") {}
  bool useRLLocomotion() const override { return true; }
  // The joint_pd RL line commands joints directly through MdlRLJointPD;
  // WBIC must NOT be grabbed in that mode or it would overwrite the leg
  // commands (it runs at a later update order).
  bool useWbc() const override { return !_joint_pd_line; }

  void setJointPdLine( bool joint_pd_line ) { _joint_pd_line = joint_pd_line; }

  void onEnter() override;
  void run() override;
  SupervisorStateName checkTransition() override;

 private:
  bool _initialized = false;
  bool _joint_pd_line = false;
  Vec3<float> _v_body_des = Vec3<float>::Zero();
};

}  // namespace quadruped

#endif  // SUPERVISOR_STATES_HH
