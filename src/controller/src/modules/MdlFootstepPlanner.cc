/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlFootstepPlanner.hh"

#include <array>

#include "controllers/LegController.h"
#include "modules/MdlCtGaitScheduler.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlStateEstimator.hh"
#include "modules/MdlWBIC.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

MdlFootstepPlanner::MdlFootstepPlanner()
    : Module(FOOTSTEPPLANNER_NAME, 0, MULTI_USER) {
  reset_();
}

void MdlFootstepPlanner::init() {
  reset_();
  loadConfig_();
  resolveModules_();
}

void MdlFootstepPlanner::uninit() {}

void MdlFootstepPlanner::activate() {
  reset_();
  loadConfig_();
  resolveModules_();
}

void MdlFootstepPlanner::deactivate() {}

void MdlFootstepPlanner::update() {
  resolveModules_();

  // In EnvPool this module runs before the leg controller and the estimator, so
  // on the first tick neither has read the robot yet: a swing planned then would
  // start at the world's origin.
  if (!_gait_scheduler || !_leg_controller_module || !_state_estimator ||
      !_state_estimator->hasEstimate()) {
    _has_targets = false;
    return;
  }

  if (!_gait_scheduler->hasSchedule()) {
    _has_targets = false;
    return;
  }
  const GaitSchedule& gait = _gait_scheduler->gaitSchedule();

  auto* leg_controller = _leg_controller_module->legController();
  if (!leg_controller) {
    _has_targets = false;
    return;
  }

  const StateEstimate<float>& state =
      _state_estimator->getCheetahStateEstimate();

  auto* quadruped = leg_controller->datas[0].quadruped;
  if (!quadruped) {
    _has_targets = false;
    return;
  }
  _config.legs = quadruped->legGeometry();
  Vec3<float> foot_leg[ula::core::kLegs];
  for (int leg = 0; leg < ula::core::kLegs; ++leg) {
    foot_leg[leg] = leg_controller->datas[leg].p;
  }

  // The force of the previous tick (the WBIC runs after this module).
  std::array<float, 12> foot_force{};
  if (_config.bump_reflex && _wbic) foot_force = _wbic->footForce();
  const float dt = static_cast<float>(CLOCK_TO_SEC(_mgr->getStepPeriod()));

  _targets = ula::core::planFootsteps(_config, _state, state, foot_leg, gait,
                                      _desired, _residuals, foot_force.data(),
                                      dt);
  _has_targets = true;
}

void MdlFootstepPlanner::loadConfig_() {
  rtcore::ConfigTable cfg;
  if (!_mgr || !_mgr->getConfigTable("footstep_planner", cfg)) return;
  _config.follow_ground = cfg.getBool("follow_ground", false);
  _config.bump_reflex = cfg.getBool("bump_reflex", false);
  _config.swing_pause = static_cast<float>(cfg.getDouble("swing_pause", 0.0));
}

void MdlFootstepPlanner::setDesiredVelocity(const RlDesiredVelocity& desired) {
  _desired = desired;
}

void MdlFootstepPlanner::setFootstepResiduals(
    const FootstepResiduals& residuals) {
  _residuals = residuals;
}

void MdlFootstepPlanner::resolveModules_() {
  if (!_mgr) return;
  if (!_gait_scheduler) {
    _gait_scheduler = dynamic_cast<MdlCtGaitScheduler*>(
        _mgr->findModule(CTGAITSCHEDULER_NAME, 0));
  }
  if (!_leg_controller_module) {
    _leg_controller_module = dynamic_cast<MdlLegController*>(
        _mgr->findModule(LEGCONTROLLER_NAME, 0));
  }
  if (!_state_estimator) {
    _state_estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
  if (!_wbic) {
    _wbic = dynamic_cast<MdlWBIC*>(_mgr->findModule(WBICMODULE_NAME, 0));
  }
}

void MdlFootstepPlanner::reset_() {
  ula::core::resetFootsteps(_state);
  _desired = RlDesiredVelocity{};
  _residuals.reset();
  _targets.reset();
  _has_targets = false;
}

}  // namespace quadruped
