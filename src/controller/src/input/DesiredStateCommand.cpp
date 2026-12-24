#include "input/DesiredStateCommand.h"

template <typename T>
void DesiredStateCommand<T>::convertToStateCommands() {
  Vec2<float> joystickLeft, joystickRight;

  if(parameters->use_rc) {
    if(rcCommand->mode == RC_mode::QP_STAND){ // Stand
      joystickLeft[0] = 0.; // Y
      joystickLeft[1] = 0.;
      joystickRight[0] = rcCommand->rpy_des[2]; // Yaw

    }else if(rcCommand->mode == RC_mode::LOCOMOTION ||
        rcCommand->mode == RC_mode::VISION){ // Walking
      joystickLeft[0] = rcCommand->v_des[1]; // Y
      joystickLeft[1] = rcCommand->v_des[0]; // X
      joystickRight[0] = rcCommand->omega_des[2]; // Yaw
      joystickRight[1] = rcCommand->omega_des[1]; // Pitch

    }else if(rcCommand->mode == RC_mode::TWO_LEG_STANCE){ // Two Contact Stand
      joystickLeft[1] = rcCommand->p_des[0]; // X
      joystickRight[0] = rcCommand->rpy_des[2]; // Yaw
      joystickRight[1] = rcCommand->rpy_des[1]; // Pitch
      joystickLeft[0] = rcCommand->rpy_des[0]; // Roll

    }else{
      joystickLeft.setZero();
      joystickRight.setZero();
    }
  } else { // No Remote Controller
    joystickLeft = gamepadCommand->leftStickAnalog;
    joystickRight = gamepadCommand->rightStickAnalog;
    trigger_pressed = gamepadCommand->a;
  }

  joystickLeft[0] *= -1.f;
  joystickRight[0] *= -1.f;

  leftAnalogStick = leftAnalogStick * (T(1) - filter) + joystickLeft * filter;
  rightAnalogStick = rightAnalogStick * (T(1) - filter) + joystickRight * filter;
}

template class DesiredStateCommand<float>;
