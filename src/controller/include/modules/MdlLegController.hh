/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLLEGCONTROLLER_HH
#define QUADRUPED_MDLLEGCONTROLLER_HH

#include <cstdint>
#include <memory>

#include "control/ControlMessages.hh"
#include "hardware/MotorHW.hh"
#include "controllers/LegController.h"
#include "dynamics/ParseURDFtoQuadruped.h"
#include "rtcore/Module.hh"
#include "rtcore/LogServer.hh"

namespace quadruped {

#define LEGCONTROLLER_NAME "MdlLegController"

class MdlControlParams;
class MdlWBIC;

class MdlLegController : public rtcore::Module {
 public:
  MdlLegController();
  ~MdlLegController() override;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  LegController<float>* legController() { return _legController.get(); }
  Quadruped<float>* quadruped() { return _quadruped; }
  void setLegCommand(const LegCommand& cmd);

 void applyCommands();

 private:
  void _updateLegData();
  void _registerLogs();
  void _unregisterLogs();
  void _updateLogBuffers();
  void _applyLegCommand(const LegCommand& cmd);

  MotorHW* _motorhw = nullptr;
  Quadruped<float>* _quadruped = nullptr;
  std::unique_ptr<Quadruped<float>> _quadruped_storage;
  std::unique_ptr<LegController<float>> _legController;
  MotorHW::state_t _jointState[12];
  Vec3<float> _max_torque = Vec3<float>(23.7f, 23.7f, 45.43f);
  MdlControlParams* _control_params = nullptr;
  MdlWBIC* _wbic = nullptr;
  LegCommand _external_command{};
  bool _has_external_command = false;

  rtcore::LogServer* _logserver = nullptr;
  uintptr_t _logIds[6] = {};
  float _log_q[12] = {0.0f};
  float _log_qd[12] = {0.0f};
  float _log_tau_cmd[12] = {0.0f};
  float _log_q_des[12] = {0.0f};
  float _log_qd_des[12] = {0.0f};
  float _log_tau_ff[12] = {0.0f};
  float _last_tau_ff[12] = {0.0f};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLLEGCONTROLLER_HH
