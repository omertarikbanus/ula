/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// The heading that the MPC gait asks the whole-body controller for.

#include <cmath>
#include <cstdio>

#include "control/core/common.hh"
#include "controllers/LegController.h"
#include "controllers/mpc/convex/ConvexMPCLocomotion.h"
#include "dynamics/ParseURDFtoQuadruped.h"

namespace {

constexpr double kDt = 0.002;

double wrap(double angle) { return std::remainder(angle, 2 * M_PI); }

struct Robot {
  bool ok = false;
  Quadruped<float> go2 = ParseURDFtoQuadruped<float>(
      "src/controller/models/go2/go2.urdf", RobotType::MINI_CHEETAH, &ok);
  LegController<float> legs{go2};
  quadruped::RobotControlParameters control;
  quadruped::MIT_UserParameters user;
  quadruped::DesiredCommand command;
  quadruped::StateEstimate<float> state;
  ConvexMPCLocomotion mpc{float(kDt), 13, synchronous(user)};

  static quadruped::MIT_UserParameters* synchronous(quadruped::MIT_UserParameters& user) {
    user.cmpc_async_solve = 0;
    return &user;
  }

  // The heading asked for in the next tick of a robot with this heading.
  double ask(double heading) {
    state.rpy = Vec3<float>(0, 0, wrap(heading));
    state.orientation = ula::core::quatFromRpy<float>(state.rpy);
    state.rBody = ula::core::rotationFromRpy<float>(state.rpy);
    state.position[2] = 0.3f;
    mpc.run(state, &legs, &go2, &control, &user, &command);
    return ok ? mpc.pBody_RPY_des[2] : NAN;
  }
};

int g_failures = 0;

void check(const char* what, double error, double limit) {
  const bool ok = std::abs(error) <= limit;
  printf("%s MPC heading, %s: off by %.4f rad\n", ok ? "ok  " : "FAIL", what, error);
  g_failures += !ok;
}

}  // namespace

int main() {
  Robot robot;
  // A robot that follows turns from 3 rad across the jump at pi.
  double heading = 3;
  check("start of the gait", wrap(robot.ask(heading) - 3), 1e-5);
  robot.command.rightAnalog[0] = 0.5;
  for (int k = 0; k < 500; ++k) heading = robot.ask(heading);
  check("0.5 rad/s for 1 s", wrap(heading - 3.5), 1e-3);

  // One that is held does not get a target far away, and turns back at once.
  double asked = 0;
  for (int k = 0; k < 1000; ++k) asked = robot.ask(heading);
  check("a robot that cannot turn", wrap(asked - heading) - 0.3, 2e-3);
  robot.command.rightAnalog[0] = -0.5;
  for (int k = 0; k < 100; ++k) asked = robot.ask(heading);
  check("the other way", wrap(asked - heading) - 0.2, 2e-3);
  return g_failures == 0 ? 0 : 1;
}
