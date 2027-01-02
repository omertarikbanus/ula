/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// The functions of include/control/core against their own maths, on the Go2 model.

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

#include "control/ControlParams.hh"
#include "control/core/action.hh"
#include "control/core/base_state.hh"
#include "control/core/footsteps.hh"
#include "control/core/force_observer.hh"
#include "control/core/gait.hh"
#include "control/core/leg.hh"
#include "control/core/whole_body.hh"
#include "dynamics/ParseURDFtoQuadruped.h"

namespace core = ula::core;
using Vec3d = Vec3<double>;

namespace {

int g_failures = 0;

// Takes any number of errors and prints the largest at the end of its scope.
struct Check {
  std::string what;
  double limit, worst = 0;
  void operator()(double error) {
    if (!(error <= worst) && !std::isnan(worst)) worst = error;  // keeps a NaN
  }
  ~Check() {
    std::cout << (worst <= limit ? "ok   " : "FAIL ") << what << ": " << worst << std::endl;
    g_failures += !(worst <= limit);
  }
};

Vec3d random3(double size) { return size * Vec3d::Random(); }  // always the same

// size 0 stands still; size 1 moves at up to 1 rad/s, 1 m/s and 5 rad/s per joint.
core::RobotState<double> robot(double size) {
  core::RobotState<double> s;
  s.orientation = ori::rpyToQuat(random3(0.4 * size));
  s.position = random3(size);
  s.omega_body = random3(size);
  s.v_body = random3(size);
  for (int leg = 0; leg < 4; ++leg) {
    s.q.segment<3>(3 * leg) = Vec3d(0, -0.8, 1.6) + random3(0.4 * size);
    s.qd.segment<3>(3 * leg) = random3(5 * size);
  }
  return s;
}

// NaN in the mass if the model or the state is bad.
core::Dynamics<double> dynamicsAt(const core::RobotState<double>& s) {
  static bool ok = false;
  static auto go2 = ParseURDFtoQuadruped<double>("src/controller/models/go2/go2.urdf",
                                                 RobotType::MINI_CHEETAH, &ok);
  static const auto model = go2.robotModel();
  core::Dynamics<double> d;
  if (!core::computeDynamics(model, s, d) || !ok) d.mass(0, 0) = NAN;
  return d;
}

// Against small steps along the motion. The force observer gets the joint torques
// that keep the velocity constant while a force acts on each foot.
void testDynamics() {
  Check inverse{"dynamics: M times its inverse is 1", 1e-8};
  Check gravity{"dynamics: gravity is M times 9.81 m/s^2 upwards [N, Nm]", 1e-8};
  Check coriolis{"dynamics: M changes at the rate C + C^T [N, Nm]", 1e-4};
  Check speed{"dynamics: foot velocity is J v [m/s]", 1e-5};
  Check bias{"dynamics: foot bias is the change of J times v [m/s^2]", 1e-4};
  Check observer{"force observer: finds the foot forces [N]", 0.1};
  const double h = 1e-5;
  for (int i = 0; i < 20; ++i) {
    const auto s = robot(1);
    const Mat3<double> r = core::rotationFromQuat(s.orientation);
    const auto after = [&](double time) {
      auto moved = s;
      const Mat3<double> turn = core::rotationFromRpy<double>(s.omega_body * time);
      moved.orientation = ori::rotationMatrixToQuaternion(turn * r);
      moved.position += r.transpose() * s.v_body * time;
      moved.q += s.qd * time;
      return dynamicsAt(moved);
    };
    const auto d = dynamicsAt(s), d0 = after(-h), d1 = after(h);
    Vec18<double> v;
    v << s.omega_body, s.v_body, s.qd;
    inverse((d.mass * d.mass_inverse - Mat18<double>::Identity()).norm());
    gravity((d.gravity - d.mass.middleCols<3>(3) * r * Vec3d(0, 0, 9.81)).norm());
    coriolis(((d1.mass - d0.mass) / (2 * h) * v - d.coriolis - d.coriolis_t_v).norm());
    const Vec3d force[4] = {random3(100), random3(100), random3(100), random3(100)};
    Vec18<double> torque = d.coriolis + d.gravity;
    for (int leg = 0; leg < 4; ++leg) {
      const Vec3d moved = (d1.foot_position[leg] - d0.foot_position[leg]) / (2 * h);
      const Vec3d sped_up = (d1.foot_velocity[leg] - d0.foot_velocity[leg]) / (2 * h);
      speed((d.foot_velocity[leg] - moved).norm() + (d.foot_jacobian[leg] * v - moved).norm());
      bias((d.foot_bias[leg] - sped_up).norm());
      torque -= d.foot_jacobian[leg].transpose() * force[leg];
    }
    core::ForceObserverState<double> memory;
    for (int k = -60; k <= 0; ++k) {
      core::updateForceObserver<double>(memory, s, after(k * h), torque.tail<12>(), 1 / h, h);
    }
    for (int leg = 0; leg < 4; ++leg) {
      observer((core::legForce<double>(d, memory.tau_d, leg, 500) - force[leg]).norm());
    }
  }
}

// Every set of stance feet, with five kinds of runs: a slow robot asked for a small
// motion, straight knees, desired forces far beyond the limits, and two usual ones.
void testWholeBody() {
  Check balance{"whole body: M v' + h = S^T tau + J^T f [N, Nm]", 1e-6};
  Check joints{"whole body: joint targets move the feet as asked [m, m/s]", 1e-6};
  Check acceleration{"whole body: feet and trunk accelerate as asked, or together [m/s^2]", 1e-6};
  Check trunk{"whole body: trunk of a slow robot accelerates as asked [m/s^2]", 0.1};
  Check straight{"whole body: joint step with straight knees [rad]", 1000};
  Check limits{"whole body: feet push with up to 650 N and 0.45 of it sideways", 1e-6};
  Check nan{"whole body and dynamics: NaN gives false", 0};
  double sideways = 0, highest = 0;
  for (int run = 0; run < 320; ++run) {
    const int kind = run / 16 % 5;
    const bool slow = kind == 0, singular = kind == 1, strong = kind == 2;
    const double size = slow ? 0.05 : 1;
    auto s = robot(size);
    for (int leg = 0; leg < 4 && singular; ++leg) s.q[3 * leg + 2] = random3(0.001)[0];
    const auto d = dynamicsAt(s);
    const Mat3<double> r = core::rotationFromQuat(s.orientation);
    core::WholeBodyConfig<double> config;
    config.kp_ori = config.kp_body = config.kp_foot = Vec3d::Constant(100);
    config.kd_ori = config.kd_body = config.kd_foot = Vec3d::Constant(10);
    config.contact_mu = quadruped::MIT_UserParameters().contact_mu;
    config.base_weight = slow || run % 3 == 0 ? 1e4 : 50;
    LocomotionCtrlData<double> target;
    target.setZero();
    target.pBody_des = s.position + random3(0.05 * size);
    target.vBody_des = random3(size);
    target.pBody_RPY_des = random3(0.2 * size);
    target.vBody_Ori_des = random3(0.5 * size);
    for (int leg = 0; leg < 4; ++leg) {
      target.contact_state[leg] = (run >> leg) & 1;
      target.pFoot_des[leg] = d.foot_position[leg] + random3(0.05);
      target.vFoot_des[leg] = random3(1);
      target.Fr_des[leg] = Vec3d(0, 0, strong ? 700 : 40) + random3(40 * size);
    }
    core::WholeBodyOutput<double> out;
    if (!core::solveWholeBody(config, s, d, target, out)) out.qdd.setConstant(NAN);
    // The robot's step to the joint targets, and its velocity at their speeds.
    const Eigen::AngleAxisd turn(core::rotationFromRpy(target.pBody_RPY_des).transpose() * r);
    const Vec3d rotation = r * turn.axis() * turn.angle();
    const Vec3d shift = r * (target.pBody_des - s.position);
    Vec18<double> step, v, rest = d.mass * out.qdd + d.coriolis + d.gravity;
    step << rotation, shift, out.q_des - s.q;
    v << r * target.vBody_Ori_des, r * target.vBody_des, out.qd_des;
    rest.tail<12>() -= out.tau_ff;
    // The force limits may change the trunk's acceleration, and all feet with it.
    SVec<double> change = out.qdd.head<6>();
    change.head<3>() -= 100 * rotation + 10 * (target.vBody_Ori_des - s.omega_body);
    change.tail<3>() -= 100 * shift + 10 * (r * target.vBody_des - s.v_body);
    for (int leg = 0; leg < 4; ++leg) {
      const auto& J = d.foot_jacobian[leg];
      const Vec3d& f = out.foot_force[leg];
      const bool swing = !(target.contact_state[leg] > 0);
      const Vec3d p_foot = swing * (target.pFoot_des[leg] - d.foot_position[leg]);
      const Vec3d v_foot = swing * target.vFoot_des[leg];
      const Vec3d a_foot = 100 * p_foot + swing * 10 * (v_foot - d.foot_velocity[leg]);
      limits(swing ? f.norm() : -f[2]);
      sideways = std::max(sideways, f.head<2>().cwiseAbs().maxCoeff() / std::max(f[2], 1.));
      highest = std::max(highest, f[2]);
      rest -= J.transpose() * f;
      if (singular) continue;
      joints((J * step - p_foot).norm() + (J * v - v_foot).norm());
      acceleration((J * out.qdd + d.foot_bias[leg] - J.leftCols<6>() * change - a_foot).norm());
    }
    balance(rest.norm());
    if (singular) straight((out.q_des - s.q).cwiseAbs().maxCoeff());
    if (slow && run % 16 == 15) trunk(change.norm());  // on all four feet
    s.v_body[run % 3] = NAN;
    nan(core::solveWholeBody(config, s, d, target, out));
    nan(!std::isnan(dynamicsAt(s).mass(0, 0)));
  }
  limits(std::abs(sideways - 0.45) + std::abs(highest - 650));
}

void testJointCommand() {
  Check motor{"joint command: torque of the motor, clamped [Nm]", 1e-9};
  Check zero{"joint command: NaN gives zero", 0};
  const Vec3d limit(23.7, 23.7, 45.43);
  for (int i = 0; i < 180; ++i) {
    LegControllerCommand<double> command;
    command.tauFeedForward = random3(40);
    command.forceFeedForward = random3(100);
    command.kpCartesian.diagonal().setConstant(100);
    command.kdCartesian.diagonal().setConstant(10);
    command.kpJoint.diagonal().setConstant(20);
    command.kdJoint.diagonal().setConstant(2);
    Vec3d q = random3(1), qd = random3(5), p = random3(0.3), v = random3(1);
    Mat3<double> J = Mat3<double>::Constant(0.1);
    command.qDes = q + random3(1);
    auto out = core::jointCommand<double>(command, q, qd, p, v, J, limit);
    const Vec3d force = command.forceFeedForward - 100 * p - 10 * v;
    const Vec3d asked = command.tauFeedForward + J.transpose() * force +
                        20 * (command.qDes - q) - 2 * qd;
    const Vec3d got = out.tau_ff + out.kp.cwiseProduct(out.q_des - q) +
                      out.kd.cwiseProduct(out.qd_des - qd);
    motor((got - asked.cwiseMin(limit).cwiseMax(-limit)).norm());
    double* input[] = {q.data(), qd.data(), p.data(), v.data(), J.data(), command.qDes.data()};
    input[i % 6][i / 6 % 3] = NAN;
    out = core::jointCommand<double>(command, q, qd, p, v, J, limit);
    for (const auto& x : {out.q_des, out.qd_des, out.tau_ff, out.kp, out.kd, out.tau_total})
      zero(x.norm());
  }
}

// A force that starts suddenly: after 1 / cutoff seconds 1 - 1/e of it must show.
void testForceObserver() {
  Check rise{"force observer: time constant is 1 / cutoff [share]", 1e-9};
  const auto s = robot(0);
  const auto d = dynamicsAt(s);  // at rest without torque the input is gravity
  for (const int ticks : {2, 5, 10}) {
    core::ForceObserverState<double> memory;
    for (int k = 0; k < ticks; ++k) {
      core::updateForceObserver<double>(memory, s, d, Vec12<double>::Zero(),
                                        1 / (0.002 * ticks), 0.002);
    }
    rise((memory.tau_d - (1 - std::exp(-1.0)) * d.gravity).norm() /
         d.gravity.norm());
  }
}

void testSwing() {
  Check ends{"swing: starts and ends where it should [m]", 1e-5};
  const Vec3<float> start(0, 0.1f, 0.02f), end(0.2f, 0, 0.05f);
  Vec3<float> p0, p1, v, a;
  core::swingPoint(start, end, 0.1f, 0, 0.25f, p0, v, a);
  core::swingPoint(start, end, 0.1f, 1, 0.25f, p1, v, a);
  ends((p0 - start).norm() + (p1 - end).norm());
  // Lifting first: straight up for 0.4 of the swing. Sinking last: over its end 0.4 early.
  core::swingPoint(start, end, 0.1f, 0.4f, 0.25f, p0, v, a, 0.4f);
  core::swingPoint(start, end, 0.1f, 0.6f, 0.25f, p1, v, a, -0.4f);
  ends((p0 - start).head<2>().norm() + (p1 - end).head<2>().norm());
  core::swingPoint(start, end, 0.1f, 1, 0.25f, p1, v, a, 0.4f);
  ends((p1 - end).norm() + v.norm());
  // With pauses: straight up for 0.2 of the swing, straight down for the last 0.2.
  core::swingPoint(start, end, 0.1f, 0.2f, 0.25f, p0, v, a, 0, 0.2f);
  core::swingPoint(start, end, 0.1f, 0.8f, 0.25f, p1, v, a, 0, 0.2f);
  ends((p0 - start).head<2>().norm() + (p1 - end).head<2>().norm());

  // The swing curves in the action: the third leg steps high, the second sinks last.
  Check curves{"action: swing curve of each leg", 1e-6};
  float action[core::kSwingCurveDim] = {};
  action[27] = 1;
  action[30] = -1;
  const auto curve = core::decodeAction({}, action, core::kSwingCurveDim, Vec3<float>::Zero()).residuals;
  for (int leg = 0; leg < 4; ++leg) {
    curves(std::abs(curve.swing_height[leg] - (leg == 2 ? 0.25 : 0.15)) +
           std::abs(curve.lift_first[leg] - (leg == 1 ? -0.5 : 0)));
  }
}

// Trots for 4 s at 0.5 m/s, turned, pitched and swaying. In float, as in the
// controller. The filter starts at a wrong speed and has 2 s to find the right one.
// Then two readings are not numbers; they must leave nothing behind.
void testGaitAndFilter(const std::string& where, const Vec3<float>& start) {
  Check clock{"gait " + where + ": phase against the clock", 1e-3};
  Check position{"state filter " + where + ": position [m]", 0.05};
  Check velocity{"state filter " + where + ": velocity [m/s]", 0.02};
  const core::GaitConfig trot{{0, .5f, .5f, 0}, {.5f, .5f, .5f, .5f}};
  const core::BaseFilterConfig<float> config{.002f, .02f, .02f, .002f, .001f, .1f, .001f};
  const Quat<double> q = ori::rpyToQuat(Vec3d(0, -0.1, 0.5));
  const Mat3<double> r = core::rotationFromQuat(q);
  const Vec3<float> p0 = start + Vec3<float>(0, 0, 0.3f), v0(0.8f, 0.2f, 0);
  core::GaitState gait_state;
  core::resetGait(gait_state, 0.002f);
  core::BaseFilterState<float> filter;
  quadruped::StateEstimate<float> state;
  for (int k = 0; k < 2000; ++k) {
    const auto gait = core::stepGait(trot, gait_state, 0.005f, 0.002f);
    const double t = k * 0.002;
    const Vec3d p(0.5 * t, 0.1 * std::sin(2 * t), 0.3), v(0.5, 0.2 * std::cos(2 * t), 0);
    const Vec3d felt(0, -0.4 * std::sin(2 * t), k == 1600 ? NAN : 9.81);
    const Vec4<float> contact = 0.5f * Vec4<float>(gait.contact_state.data());
    Vec3<float> foot[4], foot_velocity[4];
    for (int leg = 0; leg < 4; ++leg) {
      const double cycle = (k + 1) * 0.005 + trot.phase_offset[leg];
      const double phase = 2 * (cycle - std::floor(cycle)), swing = std::max(0., phase - 1);
      const double now = contact[leg] > 0 ? gait.contact_phase[leg] : 1 + gait.swing_phase[leg];
      if (std::abs(std::remainder(phase, 1)) > 1e-3) clock(std::abs(now - phase));
      const Vec3d world((leg < 2 ? 0.2 : -0.2) + 0.2 * (std::floor(cycle) + swing),
                        leg % 2 ? 0.14 : -0.14, 0);
      foot[leg] = (r * (world - p)).cast<float>();
      foot_velocity[leg] = (r * (Vec3d(swing > 0 ? 1 : 0, 0, 0) - v)).cast<float>();
    }
    if (k == 1500) foot[1][0] = NAN;
    core::setOrientation<float>(state, q.cast<float>(), {0, 0, 0}, (r * felt).cast<float>());
    if (k == 0) core::resetBaseFilter<float>(filter, p0, v0, state.rBody, foot);
    core::stepBaseFilter<float>(config, filter, state, foot, foot_velocity, contact, nullptr);
    if (t > 2) position(((state.position - start).cast<double>() - p).norm());
    if (t > 2) velocity((state.vWorld.cast<double>() - v).norm());
  }
}

// Two memories full of different rubbish must be the same after a reset.
void testReset() {
  struct Memory {
    core::GaitState gait;
    core::FootstepState steps;
    core::BaseFilterState<float> filter;
    core::ForceObserverState<float> observer;
  } memory[2];
  const Vec3<float> foot[4] = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12}};
  for (Memory& m : memory) {
    std::memset(static_cast<void*>(&m), &m == memory ? 1 : 2, sizeof(m));
    core::resetGait(m.gait, 0.002f);
    core::resetFootsteps(m.steps);
    core::resetBaseFilter<float>(m.filter, foot[0], foot[1], Mat3<float>::Identity(), foot);
    new (&m.observer) core::ForceObserverState<float>;  // its constructor is the reset
  }
  Check left{"reset: something is left of the time before", 0};
  left(std::memcmp(&memory[0], &memory[1], sizeof(Memory)) != 0);
}

}  // namespace

int main() {
  testDynamics();
  testWholeBody();
  testJointCommand();
  testForceObserver();
  testSwing();
  testGaitAndFilter("at the origin", {0, 0, 0});
  testGaitAndFilter("100 m away", {100, -100, 0});
  testReset();
  return g_failures == 0 ? 0 : 1;
}
