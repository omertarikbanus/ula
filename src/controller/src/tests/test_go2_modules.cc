/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// Modules of the Go2 program on a robot whose readings the test writes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include <Eigen/Geometry>

#include "control/core/common.hh"
#include "core/EstopLatch.hh"
#include "hardware/IMUHW.hh"
#include "hardware/MotorHW.hh"
#include "modules/MdlControlParams.hh"
#include "modules/MdlGo2Safety.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlRLJointPD.hh"
#include "modules/MdlRLPolicy.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ClockHW.hh"
#include "rtcore/ModuleManager.hh"
#include "supervisor/SupervisorStates.hh"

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
  bool ready = true;
  bool getLastReading(unsigned int, imudata_t& out) override {
    if (!ready) return false;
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

// In the driver's place: remembers why it was asked to stop the robot.
struct Driver : rtcore::Module, quadruped::EstopLatch {
  uint32_t stops = 0;
  Driver() : Module("MdlUnitreeDriver", 0, MULTI_USER) {}
  void latchEstop(uint32_t flags) override { stops |= flags; }
  void init() override {}
  void uninit() override {}
  void activate() override {}
  void deactivate() override {}
  void update() override {}
};

// In the network's place: keeps what it was shown and answers with 0, 0.1, 0.2, ...
using Observation = Eigen::Matrix<float, quadruped::MdlRLPolicy::kObsDim, 1>;
Observation g_shown;
struct Network : quadruped::RLPolicyBackend {
  bool forward(const float* obs, std::size_t obs_dim, float* action,
               std::size_t action_dim) override {
    std::copy_n(obs, obs_dim, g_shown.data());
    for (std::size_t i = 0; i < action_dim; ++i) action[i] = 0.1f * i;
    return true;
  }
};

struct Go2 {
  Motors motors;
  Imu imu;
  Clock clock;
  Driver driver;
  quadruped::MdlControlParams params;
  quadruped::MdlLegController legs;
  quadruped::MdlStateEstimator estimator;
  quadruped::MdlRLPolicy policy;
  quadruped::MdlRLJointPD joint_pd;
  quadruped::MdlGo2Safety safety;
  rtcore::ModuleManager manager;

  explicit Go2(const char* config = "") {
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
[rl_policy]
enabled = true
model_path = "none"
decimation = 1
engage_delay_s = 0.0
engage_ramp_s = 0.0
command_vx = 0.4
)");
    manager.appendConfigString(config);
    manager.finalizeConfig();
    manager.setStepPeriod(2000);
    int order = 0;
    for (rtcore::Module* module : std::initializer_list<rtcore::Module*>{
             &params, &legs, &estimator, &policy, &joint_pd, &safety, &driver}) {
      manager.addModule(module, 1, 0, order++);
      manager.activateModule(module);
    }
  }

  // The feet at this height below the hips (links of 0.213 and 0.235 m).
  void stand(double height) {
    const double bend = std::acos(height / 0.448);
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

// A policy has no gait schedule. The filter must trust no foot then, whatever
// gait ran before.
void testContactsOfPolicy() {
  Go2 robot;
  robot.estimator.setContactOverride({1, 0, 0, 1});
  robot.run(0.01);
  quadruped::RLLocomotionState policy;
  policy.setModules(&robot.params, nullptr, &robot.estimator, &robot.legs,
                    nullptr, nullptr);
  policy.onEnter();
  robot.run(0.01);
  check(robot.estimator.getCheetahStateEstimate().contactEstimate ==
            Vec4<float>::Ones(),
        "estimator: a policy does not inherit the contacts of the gait before");
}

// With the contact observer the filter trusts the feet that carry load while a
// policy walks. Here all but the first carry 40 N. A phase of 0.2 is full trust, 0
// is none.
void testContactsFromObserver() {
  Go2 robot("[state_estimator]\ncontact_observer_enable = true\n");
  robot.run(0.002);
  for (int i = 3; i < 12; ++i) {
    const auto& jacobian = robot.legs.legController()->datas[i / 3].J;
    robot.motors.joint[i].tau = -40 * jacobian(2, i % 3);
  }
  robot.run(0.5);
  const Vec4<float> phase = robot.estimator.getCheetahStateEstimate().contactEstimate;
  check(phase[0] < 0.02 && phase.tail<3>().minCoeff() > 0.18 && phase.maxCoeff() <= 0.2f,
        "estimator: a policy trusts the feet that carry load");
}

// In the mode of the deployed policy. In the loopback simulator it walks with the
// trunk 0.14 to 0.16 m over the lowest foot; a robot that lies there reads 0.06 m.
void testFallDetection() {
  using quadruped::estop::kFall;
  Go2 collapses;
  collapses.run(1);
  collapses.stand(0.14);
  collapses.run(1);
  check(collapses.driver.stops == 0, "fall detection: a robot that walks low goes on");
  collapses.stand(0.07);
  collapses.run(0.1);
  check(collapses.driver.stops == kFall, "fall detection: stops one that collapses");

  // The other gaits stand at 0.27 m or more.
  Go2 crouches;
  crouches.params.setControlMode(quadruped::ControlMode::kLocomotion);
  crouches.stand(0.3);
  crouches.run(1);
  crouches.stand(0.12);
  crouches.run(0.1);
  check(crouches.driver.stops == kFall, "fall detection: with the MPC a crouch is a fall");

  Go2 tips;
  tips.stand(0.14);
  tips.run(1);
  tips.turn(1, 0, 0);
  tips.run(0.1);
  check(tips.driver.stops == kFall, "fall detection: stops one that tips over");

  Go2 lies;
  lies.stand(0.07);
  lies.run(1);
  check(lies.driver.stops == 0, "fall detection: one that lies at the start may stand up");
  lies.motors.joint[4].pos = NAN;
  lies.run(0.1);
  check(lies.driver.stops == kFall, "fall detection: not if its state is unknown");

  // Before any valid IMU frame arrives, zero joints look 0.448 m tall and level.
  Go2 waiting;
  waiting.imu.ready = false;
  for (int i = 0; i < 12; ++i) waiting.motors.joint[i].pos = 0;
  waiting.run(1);
  waiting.imu.ready = true;
  waiting.stand(0.07);
  waiting.run(0.1);
  check(waiting.driver.stops == 0,
        "fall detection: does not arm before an estimate exists");
}

// The policy must be shown what it was shown in training: ComputeObservation() of
// src/rl_env/quadruped_pd.h, here without its noise. The robot is rolled, pitched
// and turned, and every reading is different.
void testObservation() {
  Go2 robot;
  robot.run(0.1);  // the policy is on and shall keep the heading 0
  const Eigen::Vector3d rpy(0.2, -0.3, 1.5);
  robot.turn(rpy[0], rpy[1], rpy[2]);
  robot.imu.now.acc.v[0] += 0.5;  // gives the estimate a speed
  for (int i = 0; i < 3; ++i) robot.imu.now.gyro.v[i] = 0.3 + i;
  for (int i = 0; i < 12; ++i) robot.motors.joint[i].pos += 0.01 * i;
  for (int i = 0; i < 12; ++i) robot.motors.joint[i].vel = 1 + i;
  robot.run(0.2);

  const auto& q = robot.imu.now.q.v;
  const Eigen::Matrix3d body_to_world =
      Eigen::Quaterniond(q[0], q[1], q[2], q[3]).toRotationMatrix();
  Observation trained;
  trained.segment<3>(0) = 2 * robot.estimator.getCheetahStateEstimate().vBody;
  trained.segment<3>(6) =
      (body_to_world.transpose() * Eigen::Vector3d(0, 0, -1)).cast<float>();
  trained.segment<3>(9) << 2 * 0.4, 0, 0.25 * (0.5 * (0 - rpy[2]));
  for (int i = 0; i < 3; ++i) trained[3 + i] = 0.25 * robot.imu.now.gyro.v[i];
  for (int i = 0; i < 12; ++i) {
    const auto& joint = robot.motors.joint[i];
    trained[12 + i] = joint.pos - robot.joint_pd.defaultJointPosition()[i];
    trained[24 + i] = 0.05 * joint.vel;
    trained[36 + i] = 0.1 * i;
  }
  check((g_shown - trained).cwiseAbs().maxCoeff() < 1e-3,
        "policy: is shown what it was shown in training");
  for (int i = 0; i < 48; ++i) {
    if (std::abs(g_shown[i] - trained[i]) < 1e-3) continue;
    printf("     number %d is %.3f, in training %.3f\n", i, g_shown[i], trained[i]);
  }
}

}  // namespace

int main() {
  quadruped::registerRLPolicyBackendFactory(
      [](const std::string&) -> std::unique_ptr<quadruped::RLPolicyBackend> {
        return std::make_unique<Network>();
      });
  testBadFirstReading();
  testContactsOfPolicy();
  testContactsFromObserver();
  testFallDetection();
  testObservation();
  return g_failures == 0 ? 0 : 1;
}
