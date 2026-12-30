/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlRLCommandSource.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <random>

#include "modules/MdlCtGaitScheduler.hh"
#include "modules/MdlFootstepPlanner.hh"
#include "modules/MdlRLLocomotionState.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

namespace {

// The defaults of [rl_command_source].
ula::core::ActionConfig defaultActionConfig() {
  ula::core::ActionConfig config;
  config.linear_limit = 0.5f;
  config.yaw_limit = 0.3f;
  config.force_xy_limit = 50.0f;
  config.force_z_max = 250.0f;
  config.residual_xy_scale = 0.5f;
  // Bound on the body-height residual (m), symmetric about the commanded
  // stance height. 0.05 -> [0.27, 0.37]: the upper end stays 4 cm inside the
  // 0.411 m kinematic ceiling (thigh 0.213 + calf 0.213 folded at the 0.838 rad
  // knee stop, + 0.022 foot radius), where the leg is near-singular vertically
  // and force authority collapses; the lower end keeps 7 cm over the 0.20 m
  // termination floor.
  config.height_limit = 0.05f;
  config.phase_delta_min = 0.0f;
  config.phase_delta_max = ula::core::kMaxPhaseDelta;
  config.use_range_cap = false;
  config.range_cap.setZero();
  return config;
}

}  // namespace

MdlRLCommandSource::MdlRLCommandSource()
    : Module(RLCOMMANDSOURCE_NAME, 0, MULTI_USER) {
  std::random_device rd;
  _policy_rng.seed(rd());
  resetPolicyInputs_();
  _policy_base_desired.body_velocity.setZero();
  _fixed_forces.reset();
  _fixed_residuals.reset();
  _fixed_phase_delta = ula::core::kDefaultPhaseDelta;
  _action_config = defaultActionConfig();
  _effective_desired.body_velocity.setZero();
}

void MdlRLCommandSource::init() {
  resetPolicyInputs_();
  _config_loaded = false;
  resolveModules_();
  loadConfig_();
}

void MdlRLCommandSource::uninit() {}

void MdlRLCommandSource::activate() {
  resetPolicyInputs_();
  _config_loaded = false;
  resolveModules_();
  loadConfig_();
}

void MdlRLCommandSource::deactivate() {}

void MdlRLCommandSource::update() {
  resolveModules_();
  if (!_config_loaded) {
    loadConfig_();
  }
  applyCommand_();
}

void MdlRLCommandSource::setPolicyBaseVelocity(const RlDesiredVelocity& base) {
  _policy_base_desired = base;
}

void MdlRLCommandSource::setPolicyActionNormalized(
    const std::array<float, kMaxPolicyActionDim>& action, std::size_t count) {
  _policy_action = action;
  _policy_action_count = std::min(count, kMaxPolicyActionDim);
}

void MdlRLCommandSource::setRandomStream(std::uint64_t stream_id) {
  _policy_random_stream = stream_id;
  _policy_seed_initialized = false;
}

void MdlRLCommandSource::resolveModules_() {
  if (!_mgr) return;
  if (!_gait_scheduler) {
    _gait_scheduler = dynamic_cast<MdlCtGaitScheduler*>(
        _mgr->findModule(CTGAITSCHEDULER_NAME, 0));
  }
  if (!_footstep_planner) {
    _footstep_planner = dynamic_cast<MdlFootstepPlanner*>(
        _mgr->findModule(FOOTSTEPPLANNER_NAME, 0));
  }
  if (!_rl_state) {
    _rl_state = dynamic_cast<MdlRLLocomotionState*>(
        _mgr->findModule(RLLOCOMOTIONSTATE_NAME, 0));
  }
}

std::string MdlRLCommandSource::normalizeMode_(std::string mode) {
  for (char& c : mode) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return mode;
}

void MdlRLCommandSource::loadConfig_() {
  _mode = Mode::kPolicy;
  _policy_base_desired.body_velocity.setZero();
  _policy_random_velocity_enabled = false;
  _policy_random_vx_min = -0.5f;
  _policy_random_vx_max = 0.5f;
  _policy_random_vy_min = -0.3f;
  _policy_random_vy_max = 0.3f;
  _policy_random_yaw_min = -0.3f;
  _policy_random_yaw_max = 0.3f;
  _policy_random_seed = -1;
  _action_config = defaultActionConfig();
  _fixed_desired.body_velocity.setZero();
  _fixed_forces.reset();
  _fixed_residuals.reset();
  _fixed_phase_delta = ula::core::kDefaultPhaseDelta;

  if (!_mgr) {
    _config_loaded = true;
    return;
  }

  rtcore::ConfigTable cfg;
  if (!_mgr->getConfigTable("rl_command_source", cfg)) {
    _config_loaded = true;
    return;
  }

  const std::string mode = normalizeMode_(cfg.getString("mode", "policy"));
  if (mode == "toml_fixed" || mode == "fixed") {
    _mode = Mode::kTomlFixed;
  } else {
    _mode = Mode::kPolicy;
  }

  rtcore::ConfigArray desired_arr;
  if (cfg.getArray("desired_velocity", desired_arr) && desired_arr.size() >= 3) {
    _fixed_desired.body_velocity[0] =
        static_cast<float>(desired_arr.getDoubleAt(0, 0.0));
    _fixed_desired.body_velocity[1] =
        static_cast<float>(desired_arr.getDoubleAt(1, 0.0));
    _fixed_desired.body_velocity[2] =
        static_cast<float>(desired_arr.getDoubleAt(2, 0.0));
  }

  rtcore::ConfigArray base_desired_arr;
  if (cfg.getArray("policy_base_velocity", base_desired_arr) &&
      base_desired_arr.size() >= 3) {
    _policy_base_desired.body_velocity[0] =
        static_cast<float>(base_desired_arr.getDoubleAt(0, 0.0));
    _policy_base_desired.body_velocity[1] =
        static_cast<float>(base_desired_arr.getDoubleAt(1, 0.0));
    _policy_base_desired.body_velocity[2] =
        static_cast<float>(base_desired_arr.getDoubleAt(2, 0.0));
  }

  _policy_random_velocity_enabled =
      cfg.getBool("policy_random_velocity_enabled", false);
  _policy_random_vx_min = static_cast<float>(
      cfg.getDouble("policy_random_vx_min", _policy_random_vx_min));
  _policy_random_vx_max = static_cast<float>(
      cfg.getDouble("policy_random_vx_max", _policy_random_vx_max));
  _policy_random_vy_min = static_cast<float>(
      cfg.getDouble("policy_random_vy_min", _policy_random_vy_min));
  _policy_random_vy_max = static_cast<float>(
      cfg.getDouble("policy_random_vy_max", _policy_random_vy_max));
  _policy_random_yaw_min = static_cast<float>(
      cfg.getDouble("policy_random_yaw_min", _policy_random_yaw_min));
  _policy_random_yaw_max = static_cast<float>(
      cfg.getDouble("policy_random_yaw_max", _policy_random_yaw_max));
  _policy_random_seed =
      static_cast<int>(cfg.getInt("policy_random_seed", _policy_random_seed));
  if (_policy_random_seed >= 0 && !_policy_seed_initialized) {
    const auto stream_lo = static_cast<std::uint32_t>(_policy_random_stream);
    const auto stream_hi =
        static_cast<std::uint32_t>(_policy_random_stream >> 32U);
    std::seed_seq seed{
        static_cast<std::uint32_t>(_policy_random_seed), stream_lo, stream_hi};
    _policy_rng.seed(seed);
    _policy_seed_initialized = true;
  } else if (_policy_random_seed < 0 && !_policy_seed_initialized) {
    std::random_device rd;
    _policy_rng.seed(rd());
    _policy_seed_initialized = true;
  }
  if (_policy_random_velocity_enabled && _mode == Mode::kPolicy) {
    samplePolicyBaseVelocity_();
  }

  auto read_float = [&](const char* key, float& value) {
    value = static_cast<float>(cfg.getDouble(key, value));
  };
  read_float("policy_linear_limit", _action_config.linear_limit);
  read_float("policy_yaw_limit", _action_config.yaw_limit);
  read_float("force_xy_limit", _action_config.force_xy_limit);
  read_float("force_z_max", _action_config.force_z_max);
  read_float("residual_xy_scale", _action_config.residual_xy_scale);
  read_float("height_residual_limit", _action_config.height_limit);

  read_float("phase_delta_min", _action_config.phase_delta_min);
  read_float("phase_delta_max", _action_config.phase_delta_max);
  if (_action_config.phase_delta_max < _action_config.phase_delta_min) {
    std::swap(_action_config.phase_delta_min, _action_config.phase_delta_max);
  }

  _action_config.use_range_cap = _policy_random_velocity_enabled;
  auto finite_abs = [](float value) -> float {
    return std::isfinite(value) ? std::abs(value) : 0.0f;
  };
  _action_config.range_cap = Vec3<float>(
      std::max(finite_abs(_policy_random_vx_min),
               finite_abs(_policy_random_vx_max)),
      std::max(finite_abs(_policy_random_vy_min),
               finite_abs(_policy_random_vy_max)),
      std::max(finite_abs(_policy_random_yaw_min),
               finite_abs(_policy_random_yaw_max)));

  _fixed_phase_delta = static_cast<float>(
      cfg.getDouble("phase_delta", ula::core::kDefaultPhaseDelta));

  rtcore::ConfigArray force_rows;
  if (cfg.getArray("foot_forces", force_rows)) {
    const int row_count = std::min(force_rows.size(), 4);
    for (int leg = 0; leg < row_count; ++leg) {
      rtcore::ConfigArray row;
      if (!force_rows.getArrayAt(leg, row) || row.size() < 3) {
        continue;
      }
      _fixed_forces.forces[leg][0] = static_cast<float>(row.getDoubleAt(0, 0.0));
      _fixed_forces.forces[leg][1] = static_cast<float>(row.getDoubleAt(1, 0.0));
      _fixed_forces.forces[leg][2] = static_cast<float>(row.getDoubleAt(2, 0.0));
    }
  }

  rtcore::ConfigArray residual_rows;
  if (cfg.getArray("footstep_residuals", residual_rows)) {
    const int row_count = std::min(residual_rows.size(), 4);
    for (int leg = 0; leg < row_count; ++leg) {
      rtcore::ConfigArray row;
      if (!residual_rows.getArrayAt(leg, row) || row.size() < 3) {
        continue;
      }
      _fixed_residuals.offsets[leg][0] =
          static_cast<float>(row.getDoubleAt(0, 0.0));
      _fixed_residuals.offsets[leg][1] =
          static_cast<float>(row.getDoubleAt(1, 0.0));
      _fixed_residuals.offsets[leg][2] =
          static_cast<float>(row.getDoubleAt(2, 0.0));
    }
  }

  _config_loaded = true;
}

void MdlRLCommandSource::resetPolicyInputs_() {
  _policy_action.fill(0.0f);
  _policy_action_count = 0;
}

void MdlRLCommandSource::samplePolicyBaseVelocity_() {
  auto sample_uniform = [this](float lo, float hi) {
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
      return 0.0f;
    }
    if (hi < lo) {
      std::swap(lo, hi);
    }
    std::uniform_real_distribution<float> dist(lo, hi);
    return dist(_policy_rng);
  };

  _policy_base_desired.body_velocity[0] =
      sample_uniform(_policy_random_vx_min, _policy_random_vx_max);
  _policy_base_desired.body_velocity[1] =
      sample_uniform(_policy_random_vy_min, _policy_random_vy_max);
  _policy_base_desired.body_velocity[2] =
      sample_uniform(_policy_random_yaw_min, _policy_random_yaw_max);
}

void MdlRLCommandSource::applyCommand_() {
  ula::core::ActionCommand command;
  if (_mode == Mode::kTomlFixed) {
    command.desired = _fixed_desired;
    command.forces = _fixed_forces;
    command.residuals = _fixed_residuals;
    command.phase_delta = _fixed_phase_delta;
  } else {
    command = ula::core::decodeAction(
        _action_config, _policy_action.data(),
        static_cast<int>(_policy_action_count),
        _policy_base_desired.body_velocity);
  }
  const RlDesiredVelocity& desired = command.desired;
  const FootForceTargets& forces = command.forces;
  const FootstepResiduals& residuals = command.residuals;
  const float phase_delta = command.phase_delta;

  _effective_desired = desired;
  if (_gait_scheduler) _gait_scheduler->setPhaseDelta(phase_delta);
  if (_footstep_planner) {
    _footstep_planner->setDesiredVelocity(desired);
    _footstep_planner->setFootstepResiduals(residuals);
  }
  if (_rl_state) {
    _rl_state->setDesiredVelocity(desired);
    _rl_state->setFootForces(forces);
  }
}

}  // namespace quadruped
