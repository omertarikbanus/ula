/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// The control functions of include/control/core, each against its own maths,
// on the Go2 model at random states (fixed seed).

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "control/core/base_state.hh"
#include "control/core/body_targets.hh"
#include "control/core/dynamics.hh"
#include "control/core/footsteps.hh"
#include "control/core/force_observer.hh"
#include "control/core/gait.hh"
#include "control/core/leg.hh"
#include "control/core/whole_body.hh"
#include "dynamics/ParseURDFtoQuadruped.h"

namespace core = ula::core;
using std::max;

namespace {

int g_failures = 0;

void check(const std::string& what, double error, double limit) {
  const bool ok = error <= limit;  // false for NaN
  std::cout << (ok ? "ok   " : "FAIL ") << what << ": " << error << std::endl;
  if (!ok) ++g_failures;
}

template <class T>
Quadruped<T> go2(bool sphere_foot = false) {
  bool ok = false;
  auto quad = ParseURDFtoQuadruped<T>(
      "src/controller/models/go2/go2.urdf", RobotType::MINI_CHEETAH, &ok, sphere_foot);
  if (!ok) std::exit(2);
  return quad;
}

std::mt19937 g_rng(1);
double random1(double size) {
  return std::uniform_real_distribution<double>(-size, size)(g_rng);
}
Vec3<double> random3(double size) {
  return {random1(size), random1(size), random1(size)};
}

core::RobotState<double> randomState(double knee = 1.6) {
  core::RobotState<double> s;
  s.orientation = ori::rpyToQuat(random3(0.4));
  s.position = random3(1);
  s.omega_body = random3(1);
  s.v_body = random3(1);
  for (int leg = 0; leg < 4; ++leg) {
    s.q.segment<3>(3 * leg) = Vec3<double>(0, -0.8, knee) + random3(0.4);
    s.qd.segment<3>(3 * leg) = random3(5);
  }
  return s;
}

core::RobotState<double> stillRobot() {
  core::RobotState<double> s;
  s.orientation << 1, 0, 0, 0;
  s.position = s.omega_body = s.v_body = Vec3<double>::Zero();
  s.q << 0, -0.8, 1.6, 0, -0.8, 1.6, 0, -0.8, 1.6, 0, -0.8, 1.6;
  s.qd.setZero();
  return s;
}

core::Dynamics<double> dynamicsAt(const core::RobotState<double>& s) {
  static const auto model = go2<double>().robotModel();
  core::Dynamics<double> d;
  if (!core::computeDynamics(model, s, d)) std::exit(3);
  return d;
}

// The state a short time later, moving on at the same velocities.
core::RobotState<double> later(core::RobotState<double> s, double time) {
  const Vec3<double> turn = s.omega_body * time;
  const Quat<double> o = s.orientation;
  const auto q = Eigen::Quaterniond(o[0], o[1], o[2], o[3]) *
                 Eigen::Quaterniond(Eigen::AngleAxisd(turn.norm(), turn.normalized()));
  s.position += core::rotationFromQuat(o).transpose() * s.v_body * time;
  s.orientation << q.w(), q.x(), q.y(), q.z();
  s.q += s.qd * time;
  return s;
}

void testDynamics() {
  double inverse = 0, coriolis = 0, speed = 0, bias = 0;
  const double h = 1e-5;
  for (int i = 0; i < 20; ++i) {
    const auto s = randomState();
    const auto d = dynamicsAt(s);
    const auto before = dynamicsAt(later(s, -h)), after = dynamicsAt(later(s, h));
    Vec18<double> v;
    v << s.omega_body, s.v_body, s.qd;
    inverse = max(inverse, (d.mass * d.mass_inverse - Mat18<double>::Identity()).norm());
    const Mat18<double> mass_rate = (after.mass - before.mass) / (2 * h);
    coriolis = max(coriolis, (mass_rate * v - d.coriolis - d.coriolis_t_v).norm());
    for (int leg = 0; leg < 4; ++leg) {
      const Vec3<double> moved = after.foot_position[leg] - before.foot_position[leg];
      const Vec3<double> sped_up = after.foot_velocity[leg] - before.foot_velocity[leg];
      speed = max({speed, (d.foot_jacobian[leg] * v - moved / (2 * h)).norm(),
                   (d.foot_velocity[leg] - moved / (2 * h)).norm()});
      bias = max(bias, (d.foot_bias[leg] - sped_up / (2 * h)).norm());
    }
  }
  check("dynamics: M times its inverse is 1", inverse, 1e-8);
  check("dynamics: M changes at the rate C + C^T [Nm]", coriolis, 1e-4);
  check("dynamics: foot velocity is J v [m/s]", speed, 1e-5);
  check("dynamics: foot bias is the change of J times v [m/s^2]", bias, 1e-4);
}

core::WholeBodyConfig<double> wholeBodyConfig(double base_weight) {
  core::WholeBodyConfig<double> c;
  c.kp_ori = c.kp_body = c.kp_foot = Vec3<double>::Constant(100);
  c.kd_ori = c.kd_body = c.kd_foot = Vec3<double>::Constant(10);
  c.contact_mu = 0.45;
  c.base_weight = base_weight;
  return c;
}

// Every set of stance feet, with desired forces that often break the limits.
void testWholeBody() {
  double balance = 0, friction = 0, speed = 0, acceleration = 0, failed = 0;
  for (int run = 0; run < 320; ++run) {
    const bool straight = run % 5 == 4;  // some knees almost straight
    const auto s = randomState(straight ? 0.45 : 1.6);
    const auto d = dynamicsAt(s);
    LocomotionCtrlData<double> target;
    target.setZero();
    target.pBody_des = s.position + random3(0.05);
    target.vBody_des = random3(1);
    target.pBody_RPY_des = random3(0.2);
    target.vBody_Ori_des = random3(0.5);
    for (int leg = 0; leg < 4; ++leg) {
      target.contact_state[leg] = (run >> leg) & 1;
      target.pFoot_des[leg] = d.foot_position[leg] + random3(0.05);
      target.vFoot_des[leg] = random3(1);
      target.Fr_des[leg] = Vec3<double>(0, 0, 60) + random3(40);
    }
    core::WholeBodyOutput<double> out;
    if (!core::solveWholeBody(wholeBodyConfig(run % 3 ? 50 : 1e4), s, d, target, out)) {
      ++failed;
      continue;
    }

    const Mat3<double> r = core::rotationFromQuat(s.orientation);
    Vec18<double> v, rest = d.mass * out.qdd + d.coriolis + d.gravity;
    v << r * target.vBody_Ori_des, r * target.vBody_des, out.qd_des;
    rest.tail<12>() -= out.tau_ff;
    Eigen::Matrix<double, 12, 6> trunk;
    Vec12<double> error;
    for (int leg = 0; leg < 4; ++leg) {
      const auto& J = d.foot_jacobian[leg];
      const Vec3<double>& f = out.foot_force[leg];
      Vec3<double> v_foot(0, 0, 0), a_foot(0, 0, 0);  // as asked
      if (target.contact_state[leg] > 0) {
        const double side = max(std::abs(f[0]), std::abs(f[1]));
        friction = max({friction, side - 0.45 * f[2], -f[2], f[2] - 650});
      } else {
        friction = max(friction, f.norm());
        v_foot = target.vFoot_des[leg];
        a_foot = 100 * (target.pFoot_des[leg] - d.foot_position[leg]) +
                 10 * (v_foot - d.foot_velocity[leg]);
      }
      rest -= J.transpose() * f;
      if (!straight) speed = max(speed, (J * v - v_foot).norm());
      trunk.middleRows<3>(3 * leg) = J.leftCols<6>();
      error.segment<3>(3 * leg) = J * out.qdd + d.foot_bias[leg] - a_foot;
    }
    balance = max(balance, rest.norm());
    // The force limits may change the trunk's acceleration, and all feet with it.
    error -= trunk * trunk.colPivHouseholderQr().solve(error);
    if (!straight) acceleration = max(acceleration, error.norm());
  }
  check("whole body: runs without a solution", failed, 0);
  check("whole body: M v' + h = S^T tau + J^T f [N, Nm]", balance, 1e-6);
  check("whole body: beyond the friction limits [N]", friction, 1e-6);
  check("whole body: stance feet stand, swing feet move as asked [m/s]", speed, 1e-6);
  check("whole body: and accelerate as asked [m/s^2]", acceleration, 1e-6);

  auto s = stillRobot();
  auto d = dynamicsAt(s);
  LocomotionCtrlData<double> target;
  target.setZero();
  target.contact_state.setOnes();
  core::WholeBodyOutput<double> out;
  core::solveWholeBody(wholeBodyConfig(1e4), s, d, target, out);
  double weight = -9.81 * d.mass(5, 5);
  for (const auto& f : out.foot_force) weight += f[2];
  check("whole body: standing feet carry the weight [N]", std::abs(weight), 1);

  target.pBody_des[1] = NAN;
  bool solved = core::solveWholeBody(wholeBodyConfig(50), s, d, target, out);
  s.q[4] = NAN;
  solved |= core::computeDynamics(go2<double>().robotModel(), s, d);
  check("whole body and dynamics: NaN gives false", solved, 0);
}

void testLeg() {
  const auto model = go2<double>(true).robotModel();
  const auto point = go2<double>().legGeometry(), sphere = go2<double>(true).legGeometry();
  const Vec3<double> limit(23.7, 23.7, 45.43);
  double jacobian = 0, same = 0, torque = 0, after_nan = 0;
  for (int i = 0; i < 100; ++i) {
    const auto s = randomState();
    const Mat3<double> r = core::rotationFromQuat(s.orientation);
    const int leg = i % 4;
    const Vec3<double> q = s.q.segment<3>(3 * leg), qd = s.qd.segment<3>(3 * leg);
    const Vec3<double> down = -r.col(2), step = 1e-6 * qd;
    Vec3<double> p, before, after;
    Mat3<double> J, unused;
    core::legKinematics<double>(point, leg, q - step, down, before, unused);
    core::legKinematics<double>(point, leg, q + step, down, after, unused);
    core::legKinematics<double>(point, leg, q, down, p, J);
    jacobian = max(jacobian, (J * qd - (after - before) / 2e-6).norm());

    core::Dynamics<double> d;
    core::computeDynamics(model, s, d);
    core::legKinematics<double>(sphere, leg, q, down, p, J);
    same = max(same, (r * (d.foot_position[leg] - s.position) - sphere.hip[leg] - p).norm());

    LegControllerCommand<double> command;
    command.tauFeedForward = random3(40);
    command.forceFeedForward = random3(100);
    command.qDes = q + random3(1);
    command.kpJoint.diagonal().setConstant(20);
    auto out = core::jointCommand<double>(command, q, qd, p, J * qd, J, limit);
    torque = max(torque, (out.tau_total.cwiseAbs() - limit).maxCoeff());
    command.qDes[i % 3] = NAN;
    out = core::jointCommand<double>(command, q, qd, p, J * qd, J, limit);
    after_nan += (out.tau_ff + out.kp + out.kd + out.tau_total).norm();
  }
  check("leg: J is the derivative of the position [m/s]", jacobian, 1e-6);
  check("leg: round foot where the dynamics have it [m]", same, 1e-6);
  check("leg: torque beyond its limit [Nm]", torque, 0);
  check("leg: NaN gives zero", after_nan, 0);
}

// Legs that swing about while a constant force acts on each foot. The observer
// sees only the joint torques that this motion takes.
void testForceObserver() {
  const Vec3<double> force[4] = {{20, -10, 60}, {-15, 5, 90}, {0, 0, 0}, {30, 20, -40}};
  core::ForceObserverState<double> observer;
  double error = 0;
  for (int k = 0; k < 1000; ++k) {
    auto s = stillRobot();
    Vec18<double> acceleration = Vec18<double>::Zero();
    for (int j = 0; j < 12; ++j) {
      const double rate = 5 + 0.5 * j, angle = rate * k * 0.002 + j;
      s.q[j] += 0.2 * std::sin(angle);
      s.qd[j] = 0.2 * rate * std::cos(angle);
      acceleration[6 + j] = -0.2 * rate * rate * std::sin(angle);
    }
    const auto d = dynamicsAt(s);
    Vec18<double> torque = d.mass * acceleration + d.coriolis + d.gravity;
    for (int i = 0; i < 4; ++i) torque -= d.foot_jacobian[i].transpose() * force[i];
    core::updateForceObserver<double>(observer, s, d, torque.tail<12>(), 500, 0.002);
    for (int i = 0; i < 4 && k > 100; ++i) {
      const Vec3<double> found = core::legForce<double>(d, observer.tau_d, i, 500);
      error = max(error, (found - force[i]).norm());
    }
  }
  check("force observer: finds the foot forces [N]", error, 3);
}

const core::GaitConfig kTrot{{0, .5f, .5f, 0}, {.5f, .5f, .5f, .5f}};
const core::BaseFilterConfig<float> kFilter{0.002f, 0.02f, 0.02f, 0.002f,
                                            0.001f, 0.1f,  0.001f};

// Four seconds of trot at 0.5 m/s, turned, pitched and swaying sideways. In
// float, as in the controller; the error is measured from `start`.
void testStateFilter(const std::string& where, const Vec3<float>& start) {
  core::BaseFilterState<float> filter;
  quadruped::StateEstimate<float> state;
  const Quat<double> q = ori::rpyToQuat(Vec3<double>(0, -0.1, 0.5));
  const Mat3<double> r = core::rotationFromQuat(q);
  double position = 0, velocity = 0;
  for (int k = 0; k < 2000; ++k) {
    const double t = k * 0.002;
    const Vec3<double> p(0.5 * t, 0.1 * std::sin(2 * t), 0.3);
    const Vec3<double> v(0.5, 0.2 * std::cos(2 * t), 0);
    const Vec3<double> felt(0, -0.4 * std::sin(2 * t), 9.81);
    Vec3<float> foot[4], foot_velocity[4];
    Vec4<float> phase;
    for (int leg = 0; leg < 4; ++leg) {
      const double cycle = t / 0.4 + kTrot.phase_offset[leg];
      const double swing = max(0., 2 * (cycle - std::floor(cycle)) - 1);
      const Vec3<double> foot_world((leg < 2 ? 0.2 : -0.2) + 0.2 * (std::floor(cycle) + swing),
                                    leg % 2 ? 0.14 : -0.14, 0.2 * swing * (1 - swing));
      const Vec3<double> v_world = Vec3<double>(1, 0, 1 - 2 * swing) * (swing > 0);
      foot[leg] = (r * (foot_world - p)).cast<float>();
      foot_velocity[leg] = (r * (v_world - v)).cast<float>();
      phase[leg] = swing > 0 ? 0 : 0.5f;
    }
    core::setOrientation<float>(state, q.cast<float>(), {0, 0, 0}, (r * felt).cast<float>());
    if (k == 0) {
      core::resetBaseFilter<float>(filter, start + p.cast<float>(), v.cast<float>(),
                                   state.rBody, foot);
    }
    core::stepBaseFilter<float>(kFilter, filter, state, foot, foot_velocity, phase, nullptr);
    position = max(position, ((state.position - start).cast<double>() - p).norm());
    velocity = max(velocity, (state.vWorld.cast<double>() - v).norm());
  }
  check("state filter, " + where + ": position [m]", position, 0.05);
  check("state filter, " + where + ": velocity [m/s]", velocity, 0.03);
}

void testGaitAndSwing() {
  core::GaitState state;
  core::resetGait(state, 0.002f);
  double wrong = 0, phase = 0;
  for (int k = 1; k <= 2000; ++k) {  // 0.4 % of a cycle per tick
    const auto gait = core::stepGait(kTrot, state, 0.004f, 0.002f);
    for (int leg = 0; leg < 4; ++leg) {
      const double clock = std::fmod(k * 0.004 + kTrot.phase_offset[leg], 1.0);
      if (std::abs(clock - 0.5) < 1e-3 || clock < 1e-3 || clock > 0.999) continue;
      const bool stance = clock < 0.5;
      const float now = stance ? gait.contact_phase[leg] : 1 + gait.swing_phase[leg];
      wrong += gait.contact_state[leg] != (stance ? 1.f : 0.f);
      phase = max(phase, std::abs(now - 2 * clock));
    }
  }
  check("gait: feet down at the wrong time", wrong, 0);
  check("gait: phase against the clock", phase, 1e-3);

  const Vec3<float> start(0, 0.1f, 0.02f), end(0.2f, 0, 0.05f);
  double wrong_place = 0, derivative = 0;
  for (float x : {0.f, 0.3f, 0.7f, 1.f}) {
    Vec3<float> p, v, a, before, after;
    core::swingPoint(start, end, 0.1f, x - 0.01f, 0.25f, before, v, a);
    core::swingPoint(start, end, 0.1f, x + 0.01f, 0.25f, after, v, a);
    core::swingPoint(start, end, 0.1f, x, 0.25f, p, v, a);
    derivative = max<double>(derivative, (v - (after - before) / (0.02f * 0.25f)).norm());
    if (x == 0) wrong_place = max<double>(wrong_place, (p - start).norm());
    if (x == 1) wrong_place = max<double>(wrong_place, (p - end).norm());
  }
  check("swing: starts and ends where it should [m]", wrong_place, 1e-5);
  check("swing: velocity is the derivative of the position [m/s]", derivative, 0.02);
}

// Everything that remembers something, twice for 100 ticks after a reset.
void testReset() {
  const float dt = 0.002f;
  const auto legs = go2<float>().legGeometry();
  quadruped::FootstepResiduals residuals;
  residuals.reset();
  quadruped::FootForceTargets forces;
  forces.reset();
  core::GaitState gait;
  core::FootstepState steps;
  core::BodyTargetState body;
  core::BaseFilterState<float> filter;
  std::vector<float> numbers[2];
  for (auto& run : numbers) {
    quadruped::StateEstimate<float> state;
    core::resetGait(gait, dt);
    core::resetFootsteps(steps);
    body.initialized = false;
    for (int k = 0; k < 100; ++k) {
      const float x = 0.1f * std::sin(0.1f * k);
      Vec3<float> p[4], foot[4], v[4];
      for (int leg = 0; leg < 4; ++leg) {
        p[leg] << x, 0.1f * (leg % 2) - x, x * leg - 0.3f;
        foot[leg] = legs.hip[leg] + p[leg];
        v[leg] << x, -x, x * leg;
      }
      core::setOrientation<float>(state, ori::rpyToQuat(Vec3<float>(x, -x, 0.3f)), {x, 0, 0},
                                  {x, x, 9.81f});
      if (k == 0) {
        core::resetBaseFilter<float>(filter, {1, 2, 0.3f}, {0, 0, 0}, state.rBody, foot);
      }
      const auto schedule = core::stepGait(kTrot, gait, 0.008f, dt);
      const Vec4<float> phase = 0.5f * Vec4<float>(schedule.contact_state.data());
      core::stepBaseFilter<float>(kFilter, filter, state, foot, v, phase, nullptr);
      quadruped::RlDesiredVelocity desired;
      desired.body_velocity << 0.5f, x, x;
      const float force[12] = {-100 * x * k};
      const auto footsteps = core::planFootsteps({legs, true, true}, steps, state, p, schedule,
                                                 desired, residuals, force, dt);
      const auto target =
          core::bodyTargets(body, state, schedule, footsteps, desired, forces, 0.32f, dt);
      run.push_back(steps.pitch);
      for (int i = 0; i < 3; ++i) {
        run.insert(run.end(), {state.position[i], state.vWorld[i], target.pBody_des[i],
                               target.pFoot_des[0][i], target.pFoot_des[1][i]});
      }
    }
  }
  check("reset: the 100 ticks after it differ", numbers[0] != numbers[1], 0);
}

}  // namespace

int main() {
  testDynamics();
  testWholeBody();
  testLeg();
  testForceObserver();
  testStateFilter("at the origin", {0, 0, 0});
  testStateFilter("100 m away", {100, -100, 0});
  testGaitAndSwing();
  testReset();
  return g_failures == 0 ? 0 : 1;
}
