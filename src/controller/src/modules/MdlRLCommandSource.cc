/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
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

MdlRLCommandSource::MdlRLCommandSource()
    : Module(RLCOMMANDSOURCE_NAME, 0, MULTI_USER) {
  std::random_device rd;
  _policy_rng.seed(rd());
  resetPolicyInputs_();
  _policy_base_desired.body_velocity.setZero();
  _fixed_forces.reset();
  _fixed_residuals.reset();
  _fixed_phase_delta = MdlCtGaitScheduler::kDefaultPhaseDelta;
  _phase_delta_max = MdlCtGaitScheduler::kMaxPhaseDelta;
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

void MdlRLCommandSource::setPolicyDesiredVelocity(
    const RlDesiredVelocity& desired) {
  _policy_desired = desired;
}

void MdlRLCommandSource::setPolicyBaseVelocity(const RlDesiredVelocity& base) {
  _policy_base_desired = base;
}

void MdlRLCommandSource::setPolicyFootForces(const FootForceTargets& forces) {
  _policy_forces = forces;
}

void MdlRLCommandSource::setPolicyFootstepResiduals(
    const FootstepResiduals& residuals) {
  _policy_residuals = residuals;
}

void MdlRLCommandSource::setPolicyPhaseDelta(float phase_delta) {
  _policy_phase_delta = phase_delta;
}

void MdlRLCommandSource::setPolicyActionNormalized(
    const std::array<float, kPolicyActionDim>& action, std::size_t count) {
  _policy_action = action;
  _policy_action_count = std::min(count, kPolicyActionDim);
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

float MdlRLCommandSource::mapRange_(float x, float in_min, float in_max,
                                    float out_min, float out_max) {
  if (in_max == in_min) {
    return out_min;
  }
  return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min;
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
  _policy_linear_limit = 0.5f;
  _policy_yaw_limit = 0.3f;
  _force_xy_limit = 50.0f;
  _force_z_max = 250.0f;
  _residual_xy_scale = 0.5f;
  _height_residual_limit = 0.05f;
  _phase_delta_min = 0.0f;
  _phase_delta_max = MdlCtGaitScheduler::kMaxPhaseDelta;
  _fixed_desired.body_velocity.setZero();
  _fixed_forces.reset();
  _fixed_residuals.reset();
  _fixed_phase_delta = MdlCtGaitScheduler::kDefaultPhaseDelta;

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

  _policy_linear_limit = static_cast<float>(
      cfg.getDouble("policy_linear_limit", _policy_linear_limit));
  _policy_yaw_limit = static_cast<float>(
      cfg.getDouble("policy_yaw_limit", _policy_yaw_limit));
  _force_xy_limit =
      static_cast<float>(cfg.getDouble("force_xy_limit", _force_xy_limit));
  _force_z_max =
      static_cast<float>(cfg.getDouble("force_z_max", _force_z_max));
  _residual_xy_scale = static_cast<float>(
      cfg.getDouble("residual_xy_scale", _residual_xy_scale));
  _height_residual_limit = static_cast<float>(
      cfg.getDouble("height_residual_limit", _height_residual_limit));

  _phase_delta_min = static_cast<float>(
      cfg.getDouble("phase_delta_min", _phase_delta_min));
  _phase_delta_max = static_cast<float>(
      cfg.getDouble("phase_delta_max", _phase_delta_max));
  if (_phase_delta_max < _phase_delta_min) {
    std::swap(_phase_delta_min, _phase_delta_max);
  }

  _fixed_phase_delta = static_cast<float>(
      cfg.getDouble("phase_delta", MdlCtGaitScheduler::kDefaultPhaseDelta));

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
  _policy_desired.body_velocity.setZero();
  _policy_forces.reset();
  _policy_residuals.reset();
  _policy_phase_delta = MdlCtGaitScheduler::kDefaultPhaseDelta;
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
  const bool use_fixed = (_mode == Mode::kTomlFixed);

  RlDesiredVelocity desired{};
  FootForceTargets forces{};
  FootstepResiduals residuals{};
  desired.body_velocity.setZero();
  forces.reset();
  residuals.reset();
  float phase_delta = MdlCtGaitScheduler::kDefaultPhaseDelta;

  if (use_fixed) {
    desired = _fixed_desired;
    forces = _fixed_forces;
    residuals = _fixed_residuals;
    phase_delta = _fixed_phase_delta;
  } else if (_policy_action_count >= kPolicyActionDim) {
    auto read_action = [&](std::size_t idx) -> float {
      if (idx >= _policy_action_count) {
        return 0.0f;
      }
      const float value = _policy_action[idx];
      return std::isfinite(value) ? value : 0.0f;
    };

    const float residual_vx =
        mapRange_(read_action(0), -1.0f, 1.0f, -_policy_linear_limit,
                  _policy_linear_limit);
    const float residual_vy =
        mapRange_(read_action(1), -1.0f, 1.0f, -_policy_linear_limit,
                  _policy_linear_limit);
    const float residual_yaw = mapRange_(read_action(2), -1.0f, 1.0f,
                                         -_policy_yaw_limit, _policy_yaw_limit);

    desired.body_velocity[0] = _policy_base_desired.body_velocity[0] + residual_vx;
    desired.body_velocity[1] = _policy_base_desired.body_velocity[1] + residual_vy;
    desired.body_velocity[2] =
        _policy_base_desired.body_velocity[2] + residual_yaw;

    for (int leg = 0; leg < 4; ++leg) {
      const int force_base = 3 + leg * 3;
      const int residual_base = 15 + leg * 2;
      forces.forces[leg][0] = mapRange_(read_action(force_base + 0), -1.0f, 1.0f,
                                        -_force_xy_limit, _force_xy_limit);
      forces.forces[leg][1] = mapRange_(read_action(force_base + 1), -1.0f, 1.0f,
                                        -_force_xy_limit, _force_xy_limit);
      forces.forces[leg][2] =
          mapRange_(read_action(force_base + 2), -1.0f, 1.0f, 0.0f, _force_z_max);
      residuals.offsets[leg][0] = read_action(residual_base + 0) * _residual_xy_scale;
      residuals.offsets[leg][1] = read_action(residual_base + 1) * _residual_xy_scale;
      residuals.offsets[leg][2] = 0.0f;
    }

    // Body-height residual. The only action that reaches pBody_des[2]; without
    // it the policy could be penalised for its ride height with no channel to
    // change it, which is how Beta3 settled 4.6 cm below the commanded stance.
    desired.height_residual =
        mapRange_(read_action(23), -1.0f, 1.0f, -_height_residual_limit,
                  _height_residual_limit);

    phase_delta = mapRange_(
        read_action(kPolicyActionDim - 1), -1.0f, 1.0f, _phase_delta_min,
        _phase_delta_max);
  } else {
    desired = _policy_desired;
    desired.body_velocity[0] += _policy_base_desired.body_velocity[0];
    desired.body_velocity[1] += _policy_base_desired.body_velocity[1];
    desired.body_velocity[2] += _policy_base_desired.body_velocity[2];
    forces = _policy_forces;
    residuals = _policy_residuals;
    phase_delta = _policy_phase_delta;
  }

  if (!use_fixed) {
    auto finite_abs = [](float value) -> float {
      if (!std::isfinite(value)) {
        return 0.0f;
      }
      return std::abs(value);
    };
    auto finite_abs_cap_from_range = [&](float lo, float hi) -> float {
      return std::max(finite_abs(lo), finite_abs(hi));
    };
    auto non_negative_finite = [](float value) -> float {
      if (!std::isfinite(value) || value < 0.0f) {
        return 0.0f;
      }
      return value;
    };

    float base_vx_cap = 0.0f;
    float base_vy_cap = 0.0f;
    float base_yaw_cap = 0.0f;
    if (_policy_random_velocity_enabled) {
      base_vx_cap =
          finite_abs_cap_from_range(_policy_random_vx_min, _policy_random_vx_max);
      base_vy_cap =
          finite_abs_cap_from_range(_policy_random_vy_min, _policy_random_vy_max);
      base_yaw_cap = finite_abs_cap_from_range(_policy_random_yaw_min,
                                               _policy_random_yaw_max);
    } else {
      base_vx_cap = finite_abs(_policy_base_desired.body_velocity[0]);
      base_vy_cap = finite_abs(_policy_base_desired.body_velocity[1]);
      base_yaw_cap = finite_abs(_policy_base_desired.body_velocity[2]);
    }

    const float vx_abs_cap = base_vx_cap + non_negative_finite(_policy_linear_limit);
    const float vy_abs_cap = base_vy_cap + non_negative_finite(_policy_linear_limit);
    const float yaw_abs_cap = base_yaw_cap + non_negative_finite(_policy_yaw_limit);

    desired.body_velocity[0] =
        std::clamp(desired.body_velocity[0], -vx_abs_cap, vx_abs_cap);
    desired.body_velocity[1] =
        std::clamp(desired.body_velocity[1], -vy_abs_cap, vy_abs_cap);
    desired.body_velocity[2] =
        std::clamp(desired.body_velocity[2], -yaw_abs_cap, yaw_abs_cap);
  }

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
