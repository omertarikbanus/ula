/* 
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 * 
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
*/

#include <stdio.h>
#include <memory>

#include "rtcore/ModuleManager.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/ConfigTable.hh"

#include "rtclient/LogClient.hh"
#include "rtclient/WriteASCII.hh"
#include "rtclient/WriteRaw.hh"
#include "rtclient/WriteML.hh"
#include "rtclient/WriteCSV.hh"

#include "modules/MdlStateEstimator.hh"
#include "modules/MdlControlParams.hh"
#include "modules/MdlDesiredState.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlConvexMPC.hh"
#include "modules/MdlCtGaitScheduler.hh"
#include "modules/MdlFootstepPlanner.hh"
#include "modules/MdlWBIC.hh"
#include "modules/MdlStandUp.hh"

#include "Supervisor.hh"
#include "supervisor/SupervisorStates.hh"

// IMPORTANT NOTE: Be careful with enet functions since both rtcore and rtclient
// has them separately
using namespace rtcore;

// Comment in/out beyond printf to enable/disable debug messages
#define DBGPRINT(...) //printf(__VA_ARGS__);

Supervisor::Supervisor( ) : Module("supervisor", 0, SINGLE_USER) {
  DBGPRINT("Supervisor::Supervisor\n");
};

Supervisor::~Supervisor() {
  DBGPRINT("Supervisor::~Supervisor\n");

  terminate(); 

  if (_logclient) {
    delete _logclient;
    _logclient = nullptr;
  }
};

#define LOGTHREAD_USLEEP 10000
#define LOGTHREAD_MAX_RETRY 3

void Supervisor::threadEnter() {
  DBGPRINT("Supervisor::threadEnter\n");

  bool querydone = false;

  // Try to successfully register all variables
  while (!querydone) {
    double t = _mgr->readTime();

    if (_logclient->query()) {
      // Create a new log task if necessary
      if (!_logtask) _logtask = _logclient->newLog();

      // Attempt to add all the requested variables
      bool alladded = true;
      for (const auto& varname : _logvars) {
        DBGPRINT("Supervisor: Registering variable %s for logging.\n", varname.c_str());
        if (!_logtask->addVar(varname.c_str())) {
          _mgr->warning("Supervisor", "Failed to add %s for logging.", varname.c_str());
          alladded = false;
          _logtask = nullptr;
          _logretries++;
          if (_logretries > LOGTHREAD_MAX_RETRY) {
            _mgr->warning("Supervisor", "Too many retries to register logging variables (%d). Aborting.", _logretries);
            _logenable = false; 
            setFinish(true); // Stop the thread
            querydone = true;
            break;
          }
          _logclient->query();
          break;
        }
      }
      if (alladded) {
        if (_logformat == "ascii") {
          _logwriter = new rtclient::WriteASCII(_logfile.c_str(), _logtask->varList(),
                                                "Supervisor local data log");
        } else if (_logformat == "raw") {
          _logwriter = new rtclient::WriteRaw(_logfile.c_str(), _logtask->varList(),
                                              "Supervisor local data log");
        } else if (_logformat == "matlab") {
          _logwriter = new rtclient::WriteML(_logfile.c_str(), _logtask->varList(),
                                             "Supervisor local data log");
        } else if (_logformat == "csv") {
          _logwriter = new rtclient::WriteCSV(_logfile.c_str(), _logtask->varList(),
                                              "Supervisor local data log");
        }
        t = _mgr->readTime();
        _mgr->message("Supervisor: Found all variables at t=%.3f s", t);
        querydone = true;
        break;
      }
    } else {
      DBGPRINT("Supervisor: Unable to query LogServer\n");
      _logretries++;
      if (_logretries > LOGTHREAD_MAX_RETRY) {
        _mgr->warning("Supervisor", "Too many retries to register logging variables (%d). Aborting.", _logretries);
        _logenable = false; 
        setFinish(true); // Stop the thread
        querydone = true;
        break;
      }
}
    if (!querydone) usleep(10000);
  }
}

void Supervisor::threadLoop() {
  double t = _mgr->readTime();

  if (!_logstarted) {
    if (_logenable) {
      if (t < _logstart) waitSync(); 
      t = _mgr->readTime();
      _mgr->message("Supervisor: Starting logging at t=%.3f s", t);
      _logtask->startLog(_logperiod, 0);
      _logstarted = true;
    }
  } else {
    log_line_t *d;
    while(_logtask && _logwriter && (d = _logtask->getData(0))) _logwriter->appendLine(d);
    if (_logtask->isDone()) {
      _logstarted = false;
      _logtask = nullptr;
    }
  } 

  usleep(LOGTHREAD_USLEEP); // Convert milliseconds to microseconds
}

void Supervisor::threadExit() {
  DBGPRINT("Supervisor::threadExit\n");

  if (_logtask) {
    _logtask->abortLog();
    _logtask = nullptr;
  }

  if (_logwriter) {
    delete _logwriter;
    _logwriter = nullptr;
  }

  if (_logclient) {
    delete _logclient;
    _logclient = nullptr;
  }
}
void Supervisor::init() {
  DBGPRINT("Supervisor::init\n");
  
  // LogClient does not do its own enet initialization, so we must do it here
  rtclient::enet_initialize();

  _logserver = (LogServer*) _mgr->findModule(LOGSERVER_NAME, 0);
  _refreshModules();

  _passiveState = std::make_unique<quadruped::PassiveState>();
  _standUpState = std::make_unique<quadruped::StandUpState>();
  _balanceStandState = std::make_unique<quadruped::BalanceStandState>();
  _locomotionState = std::make_unique<quadruped::LocomotionState>();
  _rlLocomotionState = std::make_unique<quadruped::RLLocomotionState>();
  _currentState = _passiveState.get();
  _nextState = quadruped::SupervisorStateName::PASSIVE;

  ConfigTable config;
  bool hasConfig = _mgr->getConfigTable("supervisor", config);

  if (hasConfig) {
    _exitTime = config.getDouble("exit_time", 0.0);
    if (config.exists("timeout")) {
      _exitTime = config.getDouble("timeout", _exitTime);
    }
    _autoTransitions = config.getBool("auto_transitions", _autoTransitions);
    _autoStandupTime = config.getDouble("auto_standup_time", _autoStandupTime);
    _autoBalanceTime = config.getDouble("auto_balance_time", _autoBalanceTime);
    _autoLocomotionTime =
        config.getDouble("auto_locomotion_time", _autoLocomotionTime);

    // Process logging configuration
    ConfigTable logconfig;
    bool hasLog = config.getTable("log", logconfig);
    if (hasLog) {
      bool logenable_config = logconfig.getBool("enable", false);
      _logstart = logconfig.getDouble("start", 0.0);
      _logfile = logconfig.getString("file_name", "supervisor.log");
      _logperiod = logconfig.getInt("period", 1);
      _logformat = logconfig.getString("file_format", "ascii");
      if (_logformat != "ascii" && _logformat != "raw" && _logformat != "matlab" && _logformat != "csv") {
        DBGPRINT("Supervisor: Unknown log format '%s'. Using 'ascii'.\n", _logformat.c_str());
        _logformat = "ascii";
      }

      _logvars.clear();

      // Read and process list of variables to log
      ConfigArray logvars;
      if (logconfig.getArray("vars", logvars)) {
        for (int i = 0; i < logvars.size(); i++) {
          std::string varname = logvars.getStringAt(i);
          if (!varname.empty()) {
            DBGPRINT("Supervisor: Adding variable %s to logging task.\n", varname.c_str());
            _logvars.push_back(varname);
          } else {
            DBGPRINT("Supervisor: Empty variable name at index %d\n", i);
          }
        }
      } else {
        DBGPRINT("Supervisor: No variables specified for logging.\n");
      }

      _logenable = false; // Disable until all parameters check out
      if (logenable_config && _logvars.size() != 0) {
        _mgr->message("Supervisor: Logging enabled to %s with %d variables", _logfile.c_str(), 
                      (int)_logvars.size());
        _logclient = new rtclient::LogClient("localhost", _logserver->getPort(), _logserver->getChannel());
        if (_logclient) {
          _logenable = true;
          _logstarted = false;
          start( "locallog", 0 ); // Start logging at low priority
        }
      }
    } else {
      DBGPRINT("Supervisor: No logging configuration found.\n");
    }
  }

  _registerLogs();

}

void Supervisor::uninit() {
  DBGPRINT("Supervisor::uninit\n");

  terminate();
  _unregisterLogs();
}

void Supervisor::stopLogging() {
  terminate();
}

void Supervisor::activate() {
  DBGPRINT("Supervisor::activate\n");
  _refreshModules();
  if (!_logserver) {
    _logserver = (LogServer*) _mgr->findModule(LOGSERVER_NAME, 0);
    _registerLogs();
  }
}

void Supervisor::deactivate() {
  DBGPRINT("Supervisor::deactivate\n");

  _applyModuleOwnership(nullptr);
}

void Supervisor::update() {
  double t = _mgr->readTime();

  // Print current time every second
  if (t - _last_print >= 1.0) {
    //printf("\rSupervisor: t=%.3f s", t);
    //fflush(stdout);
    _last_print += 1.0;
  }

  if (_exitTime > 0 && t >= _exitTime ) {
    _mgr->message("\nSupervisor: Exiting main loop at t=%.3f s", t);
    _mgr->exitMainLoop();
    return;
  }
  if (_logenable && !_logstarted && t >= _logstart) sendSync();

  _refreshModules();
  if (_controlParams) {
    _control_params_cache = *_controlParams->controlParams();
    _control_mode_cache = quadruped::toControlMode(_control_params_cache.control_mode);
    _has_control_params = true;
  } else {
    _has_control_params = false;
    _control_mode_cache = quadruped::ControlMode::kInvalid;
  }

  auto set_runtime = [&](quadruped::SupervisorState* state) {
    if (!state) return;
    state->setModules(_controlParams, _desiredState, _stateEstimator,
                      _legController, _convexMpc, _wbic, _standUp);
    state->setTiming(t, _autoTransitions, _autoStandupTime, _autoBalanceTime,
                     _autoLocomotionTime);
    state->refreshInputs();
  };

  if (!_currentState) {
    _currentState = _passiveState.get();
    set_runtime(_currentState);
    if (_currentState) {
      _currentState->onEnter();
    }
  }

  if (_currentState) {
    set_runtime(_currentState);
    _currentState->run();
    _nextState = _currentState->checkTransition();
    if (_nextState != _currentState->name()) {
      _currentState->onExit();
      switch (_nextState) {
        case quadruped::SupervisorStateName::PASSIVE:
          _currentState = _passiveState.get();
          break;
        case quadruped::SupervisorStateName::STAND_UP:
          _currentState = _standUpState.get();
          break;
        case quadruped::SupervisorStateName::BALANCE_STAND:
          _currentState = _balanceStandState.get();
          break;
        case quadruped::SupervisorStateName::LOCOMOTION:
          _currentState = _locomotionState.get();
          break;
        case quadruped::SupervisorStateName::RL_LOCOMOTION:
          _currentState = _rlLocomotionState.get();
          break;
      }
      set_runtime(_currentState);
      if (_currentState) {
        _currentState->onEnter();
      }
    }
  }

  _applyModuleOwnership(_currentState);
  _updateLogBuffers(_nextState);

  if (_controlParams && _currentState) {
    _controlParams->setControlMode(
        quadruped::SupervisorState::stateToMode(_currentState->name()));
  }
}

void Supervisor::_refreshModules() {
  if (!_mgr) return;
  if (!_controlParams) {
    _controlParams = dynamic_cast<quadruped::MdlControlParams*>(
        _mgr->findModule(CONTROL_PARAMS_NAME, 0));
  }
  if (!_stateEstimator) {
    _stateEstimator = dynamic_cast<quadruped::MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
  if (!_desiredState) {
    _desiredState = dynamic_cast<quadruped::MdlDesiredState*>(
        _mgr->findModule(DESIREDSTATE_NAME, 0));
  }
  if (!_legController) {
    _legController = dynamic_cast<quadruped::MdlLegController*>(
        _mgr->findModule(LEGCONTROLLER_NAME, 0));
  }
  if (!_convexMpc) {
    _convexMpc = dynamic_cast<quadruped::MdlConvexMPC*>(
        _mgr->findModule(MPCMODULE_NAME, 0));
  }
  if (!_wbic) {
    _wbic = dynamic_cast<quadruped::MdlWBIC*>(
        _mgr->findModule(WBICMODULE_NAME, 0));
  }
  if (!_ctGaitScheduler) {
    _ctGaitScheduler = dynamic_cast<quadruped::MdlCtGaitScheduler*>(
        _mgr->findModule(CTGAITSCHEDULER_NAME, 0));
  }
  if (!_footstepPlanner) {
    _footstepPlanner = dynamic_cast<quadruped::MdlFootstepPlanner*>(
        _mgr->findModule(FOOTSTEPPLANNER_NAME, 0));
  }
  if (!_standUp) {
    _standUp = dynamic_cast<quadruped::MdlStandUp*>(
        _mgr->findModule(STANDUPMODULE_NAME, 0));
  }
}

void Supervisor::_applyModuleOwnership(const quadruped::SupervisorState* state) {
  if (!_mgr) return;

  const bool want_mpc = state ? state->useMpc() : false;
  const bool want_rl = state ? state->useRLLocomotion() : false;
  const bool want_wbic = state ? state->useWbc() : false;
  const bool want_standup = state ? state->useStandUp() : false;

  struct ModuleEntry {
    rtcore::Module* module;
    bool want;
    bool* grabbed;
  };

  ModuleEntry entries[] = {
      {_convexMpc, want_mpc, &_grab_mpc},
      {_ctGaitScheduler, want_rl, &_grab_gait},
      {_footstepPlanner, want_rl, &_grab_footsteps},
      {_wbic, want_wbic, &_grab_wbic},
      {_standUp, want_standup, &_grab_standup},
  };

  for (auto &e : entries) {
    if (!e.module || !e.grabbed) continue;
    if (e.want) {
      if (!*e.grabbed) {
        _mgr->grabModule(e.module, this);
        *e.grabbed = true;
      }
    } else {
      if (*e.grabbed) {
        _mgr->releaseModule(e.module, this);
        *e.grabbed = false;
      }
    }
  }
}

void Supervisor::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;

  _log_active = (_currentState != nullptr) ? 1 : 0;
  const char* module_name = getName();
  _logIds[0] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "state",
      reinterpret_cast<unsigned char*>(&_log_state));
  _logIds[1] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "next_state",
      reinterpret_cast<unsigned char*>(&_log_next_state));
  _logIds[2] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "control_mode",
      reinterpret_cast<unsigned char*>(&_log_control_mode));
  _logIds[3] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "active",
      reinterpret_cast<unsigned char*>(&_log_active));
}

void Supervisor::_unregisterLogs() {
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

void Supervisor::_updateLogBuffers(quadruped::SupervisorStateName next_state) {
  _log_active = (_currentState != nullptr) ? 1 : 0;
  _log_state = _currentState
                   ? static_cast<int>(_currentState->name())
                   : static_cast<int>(quadruped::SupervisorStateName::PASSIVE);
  _log_next_state = static_cast<int>(next_state);
  _log_control_mode = _has_control_params
                          ? static_cast<int>(_control_params_cache.control_mode)
                          : -1;
}
