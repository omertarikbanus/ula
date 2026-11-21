/* 
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 * 
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
*/

#ifndef _SUPERVISOR_HH
#define _SUPERVISOR_HH

#include <memory>

#include <atomic>

#include "rtcore/Module.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/ThreadedLoop.hh"

#include "rtclient/LogClient.hh"
#include "rtclient/LogWriter.hh"
#include "control/ControlParams.hh"
#include "control/ControlMessages.hh"
#include "supervisor/OperatorModeArbiter.hh"
#include "supervisor/OperatorPlantMonitor.hh"

namespace quadruped {
class MdlControlParams;
class MdlDesiredState;
class MdlStateEstimator;
class MdlLegController;
class MdlConvexMPC;
class MdlCtGaitScheduler;
class MdlFootstepPlanner;
class MdlWBIC;
class MdlStandUp;
class MdlRLPolicy;
class MdlRLJointPD;
class SupervisorState;
enum class SupervisorStateName;
class MdlOperatorInput;
class PlantHealthProvider;
}

/** \brief Top-level supervisor module for quadruped control

  This class implements the top level behavioral supervision functionality in
  the form of a Module. It has an internal state machine with states defined by
  Supervisor::_state_t, which governs the activation/deactivation of various
  behavioral modules available to the platform. 

  In addition, it also incorporates a ThreadedLoop instance, which is used to
  perform local logging of data variables to a file, primarily intended for
  simulation environments. Various components of this logging system can be
  configured through the supervisor.log table entry in the global ModuleManager
  configuration database.

  See supervisor.toml file for configuration options and default values.

 */
class Supervisor : public rtcore::Module, rtcore::ThreadedLoop {
public:
  Supervisor( );
  ~Supervisor();

  void init();
  void uninit();
  void activate();
  void deactivate();
  void update();
  void stopLogging();

  // The threaded loop is for local logging
  void threadEnter();
  void threadLoop();
  void threadExit();

private:
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers(quadruped::SupervisorStateName next_state);
  void _refreshModules();
  void _applyModuleOwnership(const quadruped::SupervisorState* state);

  // Operator path.  Only the explicit simulator operator profile enables
  // it; everything below is inert otherwise.
  void _loadOperatorConfig();
  void _updateOperator(double now);
  quadruped::OperatorPlantInput _readPlantInput() const;
  void _applyOperatorRequest(quadruped::OperatorMode requested);

  quadruped::MdlControlParams* _controlParams = nullptr;
  quadruped::MdlDesiredState* _desiredState = nullptr;
  quadruped::MdlStateEstimator* _stateEstimator = nullptr;
  quadruped::MdlLegController* _legController = nullptr;
  quadruped::MdlConvexMPC* _convexMpc = nullptr;
  quadruped::MdlCtGaitScheduler* _ctGaitScheduler = nullptr;
  quadruped::MdlFootstepPlanner* _footstepPlanner = nullptr;
  quadruped::MdlWBIC* _wbic = nullptr;
  quadruped::MdlStandUp* _standUp = nullptr;
  quadruped::MdlRLPolicy* _rlPolicy = nullptr;
  quadruped::MdlRLJointPD* _rlJointPD = nullptr;
  quadruped::MdlOperatorInput* _operatorInput = nullptr;
  quadruped::PlantHealthProvider* _plantHealth = nullptr;
  std::unique_ptr<quadruped::OperatorModeArbiter> _operatorArbiter;
  std::unique_ptr<quadruped::OperatorPlantMonitor> _plantMonitor;
  quadruped::OperatorPlantInput _operatorPlantInput{};
  quadruped::OperatorPlantMonitorConfig _operatorPlantConfig;
  quadruped::OperatorCommand _operatorCommand{};
  quadruped::PlantObservation _operatorPlant{};
  bool _operatorConfigured = false;  // [operator_input] enabled = true
  bool _operatorConfigError = false; // enabled but unusable config
  uint64_t _operatorPlantSeq = 0;
  bool _operatorRequestRejected = false;
  bool _autoTransitionsRequested = true;
  bool _rlEnabled = false;
  bool _rlJointPdLine = true;

  std::unique_ptr<quadruped::SupervisorState> _passiveState;
  std::unique_ptr<quadruped::SupervisorState> _standUpState;
  std::unique_ptr<quadruped::SupervisorState> _balanceStandState;
  std::unique_ptr<quadruped::SupervisorState> _locomotionState;
  std::unique_ptr<quadruped::SupervisorState> _rlLocomotionState;
  quadruped::SupervisorState* _currentState = nullptr;
  quadruped::SupervisorStateName _nextState;

  bool _grab_mpc = false;
  bool _grab_gait = false;
  bool _grab_footsteps = false;
  bool _grab_wbic = false;
  bool _grab_standup = false;
  bool _grab_rlpolicy = false;
  bool _grab_rljointpd = false;

  double _last_print = 0; // Track last time we printed the current time
  double _exitTime = 0;   // Exit ModuleManager main loop after this much time
  bool _autoTransitions = true;
  double _autoStandupTime = 2.0;
  double _autoBalanceTime = 8.0;
  double _autoLocomotionTime = 10.0;

  uintptr_t _logIds[18] = {};
  int _log_state = -1;
  int _log_next_state = -1;
  int _log_control_mode = -1;
  int _log_active = 0;
  int _log_operator_enabled = 0;
  int _log_operator_latched = 1;
  int _log_operator_latch = 0;
  int _log_operator_armed = 0;
  int _log_operator_request = 0;
  int _log_operator_applied = 0;
  int _log_operator_plant_healthy = 0;
  int _log_operator_standup_complete = 0;
  int _log_operator_balance_settled = 0;
  int _log_operator_input_new = 0;
  int _log_operator_request_rejected = 0;
  float _log_operator_standup_error = 0.0f;
  int _log_operator_standup_final = 0;
  bool _has_control_params = false;
  quadruped::RobotControlParameters _control_params_cache{};
  quadruped::ControlMode _control_mode_cache = quadruped::ControlMode::kInvalid;

  // Configuration and components for local data logging
  rtcore::LogServer *_logserver = nullptr;
  // _logenable/_logstarted cross the module and logger threads: plain
  // bools would be a data race (and torn reads of the flags).
  std::atomic<bool> _logenable{false};
  std::atomic<bool> _logstarted{false};
  int _logretries = 0;
  // Starting time in seconds for logging. 0 means start immediately
  double _logstart = 0;
  unsigned int _logperiod = 1; // Default log period in milliseconds
  // Name of the log file to write to
  std::string _logfile;
  // Log format to use, can be "ascii", "raw", or "matlab"
  std::string _logformat = "ascii";
  // List of variables configured through supervisor.log.vars
  std::vector<std::string> _logvars;

  rtclient::LogClient *_logclient = nullptr;
  rtclient::LogTask   *_logtask = nullptr;
  rtclient::LogWriter *_logwriter = nullptr;
};

#endif
