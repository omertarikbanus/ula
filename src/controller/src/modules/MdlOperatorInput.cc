/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#include "modules/MdlOperatorInput.hh"

#include <cmath>

#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

namespace {
// Reject a configuration that would hold stale levels usable for motion for
// an unbounded time.  The decoder's own level timeout is 0.5 s; anything
// above that is a weakening of the input contract, so the module refuses to
// enable instead of silently accepting it.
constexpr double kMaxInputTimeoutS = 0.5;
}  // namespace

MdlOperatorInput::MdlOperatorInput()
    : Module(OPERATORINPUT_NAME, 0, MULTI_USER) {}

void MdlOperatorInput::init() {
  _loadConfig();
  _logserver = dynamic_cast<rtcore::LogServer*>(
      _mgr ? _mgr->findModule(LOGSERVER_NAME, 0) : nullptr);
  _registerLogs();
}

void MdlOperatorInput::uninit() {
  _unregisterLogs();
  _logserver = nullptr;
  _input.close();
}

void MdlOperatorInput::activate() {
  _input.close();
  _sample = OperatorSample{};
  _attached_logged = false;
  _last_attach_attempt = -1.0;
  _last_warn = -1.0;
  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(
        _mgr ? _mgr->findModule(LOGSERVER_NAME, 0) : nullptr);
    _registerLogs();
  }
}

void MdlOperatorInput::deactivate() {
  _input.close();
  _sample = OperatorSample{};
}

void MdlOperatorInput::_loadConfig() {
  _enabled = false;
  _configValid = false;
  _shm_name.clear();
  _sample = OperatorSample{};
  _input.close();

  rtcore::ConfigTable cfg;
  if (!_mgr || !_mgr->getConfigTable("operator_input", cfg)) return;

  _enabled = cfg.getBool("enabled", false);
  if (!_enabled) return;

  const std::string transport = cfg.getString("transport", "shm");
  _shm_name = cfg.getString("shm_name", "");
  const double timeout =
      cfg.getDouble("input_timeout_s", 0.10);

  if (transport != "shm") {
    _mgr->warning(OPERATORINPUT_NAME,
                  "operator input enabled with unsupported transport '%s'; "
                  "staying disabled (the operator path will stay PASSIVE)",
                  transport.c_str());
    return;
  }
  if (!isValidOperatorSnapshotName(_shm_name)) {
    _mgr->warning(OPERATORINPUT_NAME,
                  "operator input enabled with invalid shm_name '%s'; "
                  "staying disabled (the operator path will stay PASSIVE)",
                  _shm_name.c_str());
    return;
  }
  if (!std::isfinite(timeout) || timeout <= 0.0 ||
      timeout > kMaxInputTimeoutS) {
    _mgr->warning(OPERATORINPUT_NAME,
                  "operator input_timeout_s=%.3f is outside (0, %.3f]; "
                  "staying disabled (the operator path will stay PASSIVE)",
                  timeout, kMaxInputTimeoutS);
    return;
  }

  OperatorSnapshotInputConfig ic;
  ic.input_timeout_s = timeout;
  ic.trigger_threshold = static_cast<float>(
      cfg.getDouble("trigger_threshold", ic.trigger_threshold));
  if (!(ic.trigger_threshold > 0.0f && ic.trigger_threshold < 1.0f)) {
    _mgr->warning(OPERATORINPUT_NAME,
                  "operator trigger_threshold=%.3f is outside (0, 1); "
                  "staying disabled (the operator path will stay PASSIVE)",
                  ic.trigger_threshold);
    return;
  }
  _input.reset(ic);
  _configValid = true;
}

void MdlOperatorInput::_tryAttach(double now) {
  if (!_enabled || !_configValid || _input.attached()) return;
  // Retry at 5 Hz: the harness may start the controller before the feeder
  // has created the object.  Until it appears the sample stays invalid.
  if (_last_attach_attempt >= 0.0 && (now - _last_attach_attempt) < 0.2) {
    return;
  }
  _last_attach_attempt = now;

  std::string error;
  if (_input.attach(_shm_name, &error)) {
    _mgr->message(OPERATORINPUT_NAME,
                  "attached operator snapshot '%s' (loopback shared memory, "
                  "read-only)", _shm_name.c_str());
    _attached_logged = true;
    _last_warn = -1.0;
    return;
  }

  if (!_attached_logged && (_last_warn < 0.0 || (now - _last_warn) >= 2.0)) {
    _last_warn = now;
    _mgr->warning(OPERATORINPUT_NAME,
                  "operator snapshot '%s' not available: %s; operator path "
                  "stays PASSIVE until it appears",
                  _shm_name.c_str(), error.c_str());
  }
}

void MdlOperatorInput::update() {
  if (!_enabled || !_configValid) {
    _sample = OperatorSample{};
    _updateLogBuffers();
    return;
  }

  const double now = _mgr ? _mgr->readTime() : 0.0;
  _tryAttach(now);
  if (!_input.attached()) {
    _sample = OperatorSample{};
    _updateLogBuffers();
    return;
  }

  _sample = _input.poll(now);
  _updateLogBuffers();
}

void MdlOperatorInput::_registerLogs() {
  if (!_logserver) return;
  if (_logIds[0] != 0) return;
  const char* module_name = OPERATORINPUT_NAME;
  _logIds[0] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "enabled",
      reinterpret_cast<unsigned char*>(&_log_enabled));
  _logIds[1] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "attached",
      reinterpret_cast<unsigned char*>(&_log_attached));
  _logIds[2] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "valid",
      reinterpret_cast<unsigned char*>(&_log_valid));
  _logIds[3] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "new_frame",
      reinterpret_cast<unsigned char*>(&_log_new_frame));
  _logIds[4] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "session",
      reinterpret_cast<unsigned char*>(&_log_session));
  _logIds[5] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "sequence",
      reinterpret_cast<unsigned char*>(&_log_sequence));
  _logIds[6] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "buttons",
      reinterpret_cast<unsigned char*>(&_log_buttons));
  _logIds[7] = _logserver->registerVar(
      rtcore::LOG_DOUBLE, 1, module_name, "sample_age_s",
      reinterpret_cast<unsigned char*>(&_log_age_s));
  _logIds[8] = _logserver->registerVar(
      rtcore::LOG_INT, 1, module_name, "torn_reads",
      reinterpret_cast<unsigned char*>(&_log_torn_reads));
}

void MdlOperatorInput::_unregisterLogs() {
  if (!_mgr || _mgr->findModule(LOGSERVER_NAME, 0) != _logserver) {
    _logserver = nullptr;
  }
  if (!_logserver) {
    for (auto& id : _logIds) id = 0;
    return;
  }
  for (auto& id : _logIds) {
    if (id) {
      _logserver->deleteVar(id);
      id = 0;
    }
  }
}

void MdlOperatorInput::_updateLogBuffers() {
  _log_enabled = _enabled ? 1 : 0;
  _log_attached = _input.attached() ? 1 : 0;
  _log_valid = _sample.levels_valid ? 1 : 0;
  _log_new_frame = _sample.frame.new_frame ? 1 : 0;
  _log_session = static_cast<int>(_sample.frame.session);
  _log_sequence = static_cast<int>(_sample.frame.sequence);
  _log_buttons = static_cast<int>(_sample.buttons);
  _log_age_s = _input.lastAcceptWall() >= 0.0 && _mgr
                   ? _mgr->readTime() - _input.lastAcceptWall()
                   : -1.0;
  _log_torn_reads = static_cast<int>(_input.tornReads());
}

}  // namespace quadruped
