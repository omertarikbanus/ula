/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// Modules of the Go2 program on a robot whose readings the test writes.

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "control/core/common.hh"
#include "core/EstopLatch.hh"
#include "hardware/IMUHW.hh"
#include "hardware/MotorHW.hh"
#include "modules/MdlControlParams.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ClockHW.hh"
#include "rtcore/ModuleManager.hh"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  g_failures += !ok;
}

struct Motors : MotorHW {
  state_t joint[12];
  unsigned int max_index() override { return 12; }
  void getState(unsigned int i, state_t& out) override { out = joint[i]; }
  status_t getStatus(unsigned int) override { return STATUS_READY; }
  bool isenabled(unsigned int) override { return true; }
  bool isCalibrated(unsigned int) override { return true; }
  void enable(unsigned int) override {}
  void disable(unsigned int) override {}
  void setCommand(unsigned int, cmd_t&) override {}
  void getCommand(unsigned int, cmd_t&) override {}
  void calibrate(unsigned int, double) override {}
};

struct Imu : IMUHW {
  imudata_t now;
  bool getLastReading(unsigned int, imudata_t& out) override {
    out = now;
    return true;
  }
  status_t getStatus(unsigned int) override { return STATUS_READY; }
};

struct Clock : rtcore::ClockHW {
  rtcore::CLOCK now = 0;
  rtcore::CLOCK readClock() override { return now; }
  void waitPeriod() override { now += _period; }
};

struct Go2 {
  Motors motors;
  Imu imu;
  Clock clock;
  quadruped::MdlControlParams params;
  quadruped::MdlLegController legs;
  quadruped::MdlStateEstimator estimator;
  rtcore::ModuleManager manager;

  Go2() {
    MotorHW::setThreadInstance(&motors);
    IMUHW::setThreadInstance(&imu);
    rtcore::ClockHW::setThreadInstance(&clock);
    turn(0, 0, 0);
    stand(0.2);
    manager.appendConfigString(R"(
[control_parameters]
control_mode = 5
[simulation]
urdf_path = "src/controller/models/go2/go2.urdf"
)");
    manager.finalizeConfig();
    manager.setStepPeriod(2000);
    int order = 0;
    for (rtcore::Module* module :
         std::initializer_list<rtcore::Module*>{&params, &legs, &estimator}) {
      manager.addModule(module, 1, 0, order++);
      manager.activateModule(module);
    }
  }

  // The feet under the hips, at this height below them (links of 0.213 m).
  void stand(double height) {
    const double bend = std::acos(height / 0.426);
    for (int i = 0; i < 12; ++i) {
      motors.joint[i].pos = i % 3 == 0 ? 0 : i % 3 == 1 ? -bend : 2 * bend;
    }
  }

  // Attitude in rad; the robot does not accelerate.
  void turn(double roll, double pitch, double yaw) {
    const Vec3<double> rpy(roll, pitch, yaw);
    const Quat<double> q = ula::core::quatFromRpy<double>(rpy);
    const Vec3<double> up =
        ula::core::rotationFromRpy<double>(rpy) * Vec3<double>(0, 0, 9.81);
    for (int i = 0; i < 4; ++i) imu.now.q.v[i] = q[i];
    for (int i = 0; i < 3; ++i) {
      imu.now.acc.v[i] = up[i];
      imu.now.gyro.v[i] = 0;
    }
  }

  void run(double seconds) {
    for (int k = 0; k < std::lround(seconds / 0.002); ++k) manager.stepOnce();
  }
};

// The first reading seeds the state filter.
void testBadFirstReading() {
  Go2 robot;
  robot.motors.joint[4].pos = NAN;
  robot.run(0.002);
  robot.stand(0.2);
  robot.run(0.1);
  const auto& state = robot.estimator.getCheetahStateEstimate();
  check(state.position.allFinite() && state.vBody.allFinite(),
        "estimator: a first reading that is not a number leaves nothing behind");
}

}  // namespace

int main() {
  testBadFirstReading();
  return g_failures == 0 ? 0 : 1;
}
