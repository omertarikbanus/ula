/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_CONTROL_MESSAGES_HH
#define QUADRUPED_CONTROL_MESSAGES_HH

#include <array>
#include <cstdint>
#include <cstring>

#include "controllers/LegController.h"
#include "input/GamepadCommand.h"
#include "input/rt_rc_interface.h"
#include "types/cppTypes.h"

namespace quadruped {

enum class ControlMode : int {
  kPassive = 0,
  kStandUp = 1,
  kBalanceStand = 3,
  kLocomotion = 4,
  kRlLocomotion = 5,
  kInvalid = 100,
};

inline ControlMode toControlMode(double mode_value) {
  return static_cast<ControlMode>(static_cast<int>(mode_value));
}

struct DesiredCommand {
  GamepadCommand gamepad{};
  rc_control_settings rc{};
  Vec2<float> leftAnalog = Vec2<float>::Zero();
  Vec2<float> rightAnalog = Vec2<float>::Zero();
  bool trigger_pressed = false;

  void reset() {
    gamepad.zero();
    std::memset(&rc, 0, sizeof(rc));
    leftAnalog.setZero();
    rightAnalog.setZero();
    trigger_pressed = false;
  }
};

struct RlDesiredVelocity {
  Vec3<float> body_velocity = Vec3<float>::Zero();  // [vx, vy, yaw_rate]
  // Policy offset on the commanded stance height (m). Zero for every non-RL
  // path and for toml_fixed mode, so the baseline keeps a constant height.
  float height_residual = 0.0f;
};

struct FootForceTargets {
  Vec3<float> forces[4];

  void reset() {
    for (auto& force : forces) {
      force.setZero();
    }
  }
};

struct FootstepResiduals {
  static constexpr float kNominalSwingHeight = 0.10f;
  Vec3<float> offsets[4];
  // Height (m) the swing feet rise above where they left the ground.
  float swing_height = kNominalSwingHeight;

  void reset() {
    for (auto& offset : offsets) {
      offset.setZero();
    }
    swing_height = kNominalSwingHeight;
  }
};

struct GaitSchedule {
  std::array<float, 4> contact_state{{1.f, 1.f, 1.f, 1.f}};
  std::array<float, 4> contact_phase{{0.f, 0.f, 0.f, 0.f}};
  std::array<float, 4> swing_phase{{0.f, 0.f, 0.f, 0.f}};
  std::array<float, 4> stance_duration{{0.f, 0.f, 0.f, 0.f}};
  std::array<float, 4> swing_duration{{0.f, 0.f, 0.f, 0.f}};
  float gait_phase = 0.0f;
  float delta_theta = 0.0f;
};

struct FootstepTargets {
  Vec3<float> pFoot_des[4];
  Vec3<float> vFoot_des[4];
  Vec3<float> aFoot_des[4];
  // The ground under the robot, fitted to the stance feet: its rise per metre
  // along world x and y, and its height below the trunk. Zero (flat ground at
  // z = 0) unless [footstep_planner] follow_ground is on.
  Vec2<float> ground_slope = Vec2<float>::Zero();
  float ground_height = 0.0f;
  // Share of the bump reflex's time left: 1 when a front foot has just hit
  // something, 0 without a recent bump. Zero unless [footstep_planner]
  // bump_reflex is on.
  float bump = 0.0f;

  void reset() {
    for (int i = 0; i < 4; ++i) {
      pFoot_des[i].setZero();
      vFoot_des[i].setZero();
      aFoot_des[i].setZero();
    }
    ground_slope.setZero();
    ground_height = 0.0f;
    bump = 0.0f;
  }
};

struct LegCommand {
  LegControllerCommand<float> commands[4];
  ControlMode source_mode = ControlMode::kInvalid;
  double timestamp = 0.0;

  void reset() {
    for (auto& cmd : commands) {
      cmd.zero();
    }
    source_mode = ControlMode::kInvalid;
    timestamp = 0.0;
  }
};

}  // namespace quadruped

#endif  // QUADRUPED_CONTROL_MESSAGES_HH
