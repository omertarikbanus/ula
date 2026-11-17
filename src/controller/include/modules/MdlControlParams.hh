/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLCONTROLPARAMS_HH
#define QUADRUPED_MDLCONTROLPARAMS_HH

#include <ostream>

#include "rtcore/Module.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "control/ControlParams.hh"
#include "control/ControlMessages.hh"

namespace quadruped {

#define CONTROL_PARAMS_NAME "MdlControlParams"

class MdlControlParams : public rtcore::Module {
 public:
  MdlControlParams();
  ~MdlControlParams() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  RobotControlParameters* controlParams() { return &_controlParams; }
  const RobotControlParameters& controlParams() const { return _controlParams; }
  MIT_UserParameters* userParams() { return &_userParams; }
  const MIT_UserParameters& userParams() const { return _userParams; }
  void setControlMode(ControlMode mode);
  void dumpEffectiveParameters(std::ostream& out) const;

  // True only when QUADCONTROL_PARITY_DUMP is set in the environment. The dump
  // is diagnostic, for evaluations/parity_check.py, and is off by default: the
  // RL runtime recreates its modules on every episode reset, so an unguarded
  // dump would write 13 flushed lines per reset for a whole training run.
  static bool parityDumpEnabled();

 private:
  void _loadConfig();

  RobotControlParameters _controlParams;
  MIT_UserParameters _userParams;
  bool _override_control_mode = false;
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLCONTROLPARAMS_HH
