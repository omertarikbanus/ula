/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLSTANDUP_HH
#define QUADRUPED_MDLSTANDUP_HH

#include <array>

#include "types/cppTypes.h"
#include "control/ControlMessages.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define STANDUPMODULE_NAME "MdlStandUp"

class MdlControlParams;
class MdlLegController;

class MdlStandUp : public rtcore::Module {
 public:
  MdlStandUp();
  ~MdlStandUp() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

 private:
 void _captureInitialFootPos();
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers(float progress, bool active);

  std::array<Vec3<float>, 4> _iniFootPos{};
  int _iter = 0;
  RobotControlParameters _control_params_cache{};
  LegCommand _last_command{};
  MdlControlParams* _control_params_module = nullptr;
  MdlLegController* _leg_controller_module = nullptr;

  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[6] = {};
  int _log_active = 0;
  int _log_iter = 0;
  int _log_control_mode = -1;
  float _log_progress = 0.0f;
  float _log_foot_z_des[4] = {};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLSTANDUP_HH
