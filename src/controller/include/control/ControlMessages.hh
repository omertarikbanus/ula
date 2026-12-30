/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_CONTROL_MESSAGES_HH
#define QUADRUPED_CONTROL_MESSAGES_HH

#include <cstdint>
#include <cstring>

#include "control/core/messages.hh"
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
