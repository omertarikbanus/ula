/* 
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 * 
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
*/

#ifndef QUADRUPED_MDLGO2SAFETY_HH
#define QUADRUPED_MDLGO2SAFETY_HH

#include "core/EstopLatch.hh"
#include "rtcore/Module.hh"

#define GO2SAFETY_NAME "MdlGo2Safety"

namespace quadruped {

class MdlControlParams;
class MdlStateEstimator;
class RemoteStateProvider;
class OperatorDeadmanProvider;

/**
 * Robot safety gate for the Go2 (audit blocker B3, plan §6.2 layer 2).
 *
 * Two independent gates latch the estop -- which turns every published
 * command into damping:
 *   - Fall detection (arms only after the robot has been upright for a
 *     moment, since the bring-up pose is lying down): a roll/pitch/height
 *     violation or a non-finite state estimate. roll/pitch limits match
 *     the RL training termination thresholds; fall_height sits between
 *     the collapsed pose (~0.12 m) and the RL gait height (~0.20 m).
 *   - Deadman (runs from activation, independent of arming): with
 *     deadman_required, every non-passive mode needs a live deadman. When
 *     [operator_input] is enabled the deadman is the operator input's
 *     (F710) fresh+held flag; otherwise it is R1 on the Unitree remote.
 *
 * Violations must persist briefly (debounce) so gait bob or estimator
 * noise cannot stop a healthy robot. Inert on backends without an
 * EstopLatch (path A/sim).
 */
class MdlGo2Safety : public rtcore::Module {
 public:
  MdlGo2Safety();
  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

 private:
  void resolveModules_();

  EstopLatch* _latch = nullptr;
  MdlStateEstimator* _estimator = nullptr;
  MdlControlParams* _control_params = nullptr;
  RemoteStateProvider* _remote = nullptr;
  OperatorDeadmanProvider* _operator = nullptr;

  // [go2_safety] limits (rad / m).
  double _fall_roll = 0.8;
  double _fall_pitch = 1.0;
  double _fall_height = 0.15;
  bool _deadman_required = false;

  // Arming hysteresis (fixed, not configurable): the robot counts as up
  // after _upright_need ticks net above the upright thresholds. Violations
  // latch after _viol_need ticks (debounce). Both tick counts come from the
  // loop period in init().
  bool _armed = false;
  bool _resolve_retry_done = false;
  int _upright_ticks = 0;
  int _upright_need = 250;
  int _viol_need = 25;
  int _fall_ticks = 0;
  int _deadman_ticks = 0;

  bool _fall_warned = false;
  bool _deadman_warned = false;
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLGO2SAFETY_HH
