/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLOPERATORINPUT_HH
#define QUADRUPED_MDLOPERATORINPUT_HH

#include <cstdint>
#include <string>

#include "core/OperatorDeadman.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/Module.hh"
#include "supervisor/OperatorSnapshotInput.hh"

namespace quadruped {

#define OPERATORINPUT_NAME "MdlOperatorInput"

/** \brief Single owner of the simulator operator snapshot.
 *
 * This module is the only consumer that opens the POSIX shm object.  It
 * polls it once per control tick and exposes the decoded sample to the two
 * in-process consumers:
 *
 *   - Supervisor: `frame()` feeds the operator mode arbiter;
 *   - MdlDesiredState: `levels()` feeds the gamepad command path.
 *
 * It deliberately has no mode/estop/control-mode writer and no latch.  When
 * disabled (the default for every profile except the explicit
 * unitree_go2_loopback_operator profile) it does nothing at all.
 */
class MdlOperatorInput : public rtcore::Module,
                         public OperatorDeadmanProvider {
 public:
  MdlOperatorInput();
  ~MdlOperatorInput() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  bool operatorDeadmanActive() const override { return _enabled; }
  bool operatorDeadmanHeld() const override {
    return _enabled && _sample.frame.fresh && _sample.frame.deadman;
  }

  bool enabled() const { return _enabled; }
  bool attached() const { return _input.attached(); }
  const std::string& shmName() const { return _shm_name; }

  /** \brief The latest arbiter frame (valid or explicitly invalid). */
  const OperatorFrame& frame() const { return _sample.frame; }
  /** \brief The latest decoded levels (same single snapshot read). */
  const OperatorSample& sample() const { return _sample; }
  bool levelsValid() const { return _sample.levels_valid; }
  bool motionAllowed() const {
    return enabled() && OperatorSnapshotInput::motionAllowed(_sample);
  }

  std::uint64_t receivedFrames() const { return _input.receivedFrames(); }
  std::uint64_t tornReads() const { return _input.tornReads(); }

 private:
  void _loadConfig();
  void _tryAttach(double now);
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers();

  bool _enabled = false;       // explicit [operator_input] enabled = true
  bool _configValid = false;   // transport/name/timeout accepted
  std::string _shm_name;
  OperatorSnapshotInput _input;
  OperatorSample _sample{};
  double _last_attach_attempt = -1.0;
  double _last_warn = -1.0;
  bool _attached_logged = false;

  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[9] = {};
  int _log_enabled = 0;
  int _log_attached = 0;
  int _log_valid = 0;
  int _log_new_frame = 0;
  int _log_session = 0;
  int _log_sequence = 0;
  int _log_buttons = 0;
  double _log_age_s = 0.0;
  int _log_torn_reads = 0;
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLOPERATORINPUT_HH
