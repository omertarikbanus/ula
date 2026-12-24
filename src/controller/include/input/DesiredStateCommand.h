/*!
 * @file DesiredStateCommand.h
 * @brief Converts a joystick or RC command into filtered stick commands.
 */

#ifndef DESIRED_STATE_COMMAND_H
#define DESIRED_STATE_COMMAND_H

#include "types/cppTypes.h"

#include "estimators/StateEstimatorTypes.hh"
#include "input/GamepadCommand.h"
#include "input/rt_rc_interface.h"

template <typename T>
class DesiredStateCommand {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  // Initialize with the GamepadCommand struct
  DesiredStateCommand(GamepadCommand* command, rc_control_settings* rc_command,
                      quadruped::RobotControlParameters* _parameters) {
    gamepadCommand = command;
    rcCommand = rc_command;
    parameters = _parameters;

    leftAnalogStick.setZero();
    rightAnalogStick.setZero();
  }

  void convertToStateCommands();

  Vec2<float> leftAnalogStick;
  Vec2<float> rightAnalogStick;

  const rc_control_settings* rcCommand;
  const GamepadCommand* gamepadCommand;

  bool trigger_pressed = false;

private:
  quadruped::RobotControlParameters* parameters;

  const T filter = 0.1;
};

#endif
