/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// The contact-consistent disturbance estimator (Ozden et al., CASE 2024;
// control/core/force_observer.hh) against the model's own dynamics:
//  - the columns of the foot Jacobian for the base's linear velocity;
//  - a static stance with known foot forces and four feet in contact;
//  - one solve against the paper's stacked system, solved as one large
//    least-squares problem;
//  - a leg whose force does not follow from its torques.

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "control/core/force_observer.hh"
#include "dynamics/ParseURDFtoQuadruped.h"
#include "dynamics/Quadruped.h"
#include "math/orientation_tools.h"

using ula::core::Dynamics;
using ula::core::RobotState;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what, double value) {
  std::cout << (ok ? "ok   " : "FAIL ") << what << ": " << value << std::endl;
  if (!ok) ++g_failures;
}

Quadruped<double> parseGo2() {
  bool ok = false;
  Quadruped<double> quad = ParseURDFtoQuadruped<double>(
      "src/controller/models/go2/go2.urdf", RobotType::MINI_CHEETAH, &ok);
  if (!ok) std::exit(2);
  return quad;
}

RobotState<double> stance(double knee) {
  RobotState<double> s;
  s.orientation << 1, 0, 0, 0;
  s.position.setZero();
  s.omega_body.setZero();
  s.v_body.setZero();
  s.q.setZero();
  s.qd.setZero();
  for (int leg = 0; leg < 4; ++leg) s.q.segment<3>(3 * leg) << 0.0, 0.8, knee;
  return s;
}

RobotState<double> moving() {
  RobotState<double> s = stance(-1.5);
  s.orientation = ori::rpyToQuat(Vec3<double>(0.1, -0.2, 0.3));
  s.omega_body << 0.4, -0.3, 0.5;
  s.v_body << 0.6, -0.2, 0.1;
  for (int j = 0; j < 12; ++j) {
    s.q(j) += 0.05 * j - 0.3;
    s.qd(j) = std::sin(1.3 * j) * 3.0;
  }
  return s;
}

// Stops the test if a result is not finite.
template <class T>
Dynamics<T> dynamicsAt(Quadruped<T> quad, const RobotState<T>& s) {
  Dynamics<T> d;
  if (!ula::core::computeDynamics(quad.robotModel(), s, d)) std::exit(2);
  return d;
}

void testBodyCentreJacobian() {
  const RobotState<double> s = moving();
  const Dynamics<double> d = dynamicsAt(parseGo2(), s);
  const Mat3<double> R = ori::quaternionToRotationMatrix(s.orientation).transpose();
  const double err = (d.foot_jacobian[0].middleCols<3>(3) - R).norm();
  check(err < 1e-12, "body-centre Jacobian, linear velocity columns, vs model", err);
}

// Robot at rest, four feet in contact; joint torques hold the minimum-norm
// foot forces that balance gravity. No external force on the body.
void testStaticStance() {
  const RobotState<double> state = stance(-1.5);
  const Dynamics<double> dynamics = dynamicsAt(parseGo2(), state);
  const DVec<double> grav = dynamics.gravity;

  Eigen::Matrix<double, 6, 12> Jb;
  for (int leg = 0; leg < 4; ++leg) {
    Jb.block<6, 3>(0, 3 * leg) =
        dynamics.foot_jacobian[leg].leftCols<6>().transpose();
  }
  const Eigen::Matrix<double, 12, 1> f =
      Jb.completeOrthogonalDecomposition().solve(grav.head<6>());
  DVec<double> tau = grav.tail(12);
  for (int leg = 0; leg < 4; ++leg) {
    tau -= dynamics.foot_jacobian[leg].rightCols<12>().transpose() *
           f.segment<3>(3 * leg);
  }

  ula::core::ForceObserverState<double> observer;
  ula::core::ExternalForceState<double> filter;
  float foot[12], body[3];
  for (int k = 0; k < 2000; ++k) {
    ula::core::updateForceObserver<double>(observer, state, dynamics, tau, 500, 0.002);
    ula::core::updateExternalForces<double>(filter, state, dynamics, observer.tau_d, tau,
                                            Vec4<double>::Ones(), foot, body);
  }

  double foot_err = 0, fz_sum = 0;
  for (int leg = 0; leg < 4; ++leg) {
    const Vec3<double> est(foot[3 * leg], foot[3 * leg + 1], foot[3 * leg + 2]);
    foot_err = std::max(foot_err, (est - f.segment<3>(3 * leg)).norm());
    fz_sum += est[2];
    std::cout << "     leg " << leg << " est " << est.transpose()
              << "  true " << f.segment<3>(3 * leg).transpose() << std::endl;
  }
  const Vec3<double> body_est(body[0], body[1], body[2]);
  std::cout << "     body force est " << body_est.transpose() << std::endl;
  const double weight = grav(5);  // base z row of g = m g in body coordinates
  check(std::abs(fz_sum + body_est[2] - weight) < 0.02 * weight,
        "static: sum foot Fz + body Fz vs weight " + std::to_string(weight),
        fz_sum + body_est[2]);
  check(foot_err < 0.05 * weight / 4, "static: max foot force error [N]", foot_err);
  check(body_est.norm() < 0.02 * weight, "static: body force [N]", body_est.norm());
  check(filter.joint_acceleration.norm() < 1e-3, "static: joint acc",
        filter.joint_acceleration.norm());
}

// Eq. (21) as the paper writes it, for the 18 forces (moment and force on the
// base, then the feet; world frame) and the 12 joint accelerations. Returns the
// smallest singular value; the solution is that of minimum norm, with singular
// values up to 0.001 taken as zero.
double solveStacked(const RobotState<double>& s, const Dynamics<double>& d,
                    const Vec18<double>& tau_d, const Vec12<double>& torque,
                    const Vec18<double>& v_dot, const Vec4<double>& contact,
                    Eigen::VectorXd& x) {
  const Mat3<double> to_world =
      ori::quaternionToRotationMatrix(s.orientation).transpose();
  Mat18<double> J = Mat18<double>::Zero();
  J.block<3, 3>(0, 0) = J.block<3, 3>(3, 3) = to_world;
  int contacts = 0;
  for (int leg = 0; leg < 4; ++leg) {
    J.block<3, 18>(6 + 3 * leg, 0) = d.foot_jacobian[leg];
    if (contact[leg] > 0) ++contacts;
  }
  Vec18<double> drive = -d.coriolis - d.gravity;
  drive.tail<12>() += torque;
  const int sub = 3 * contacts;
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(48 + sub, 30);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(48 + sub);
  A.block(0, 0, 18, 18) = J.transpose();
  b.head(18) = tau_d;
  int row = 18;
  for (int leg = 0; leg < 4; ++leg) {
    if (!(contact[leg] > 0)) continue;
    const Eigen::Matrix<double, 3, 18> P = d.foot_jacobian[leg] * d.mass_inverse;
    A.block(row, 0, 3, 18) = P * J.transpose();
    b.segment(row, 3) = -P * drive - d.foot_bias[leg];
    row += 3;
  }
  A.block(row, 0, 18, 18) = -J.transpose();
  A.block(row, 18, 18, 12) = d.mass.rightCols<12>();
  b.segment(row, 18) = drive - d.mass.leftCols<6>() * v_dot.head<6>();
  A.block(row + 18, 18, 12, 12).setIdentity();
  b.tail(12) = v_dot.tail<12>();
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  svd.setThreshold(0.001 / svd.singularValues()(0));
  x = svd.solve(b);
  return svd.singularValues()(29);
}

template <class T>
double relativeError(const RobotState<double>& s, const Vec18<double>& tau_d, const Vec12<double>& torque,
                     const Vec18<double>& v_dot, const Vec4<double>& contact,
                     const Eigen::VectorXd& x) {
  static const Quadruped<T> quad = [] {
    bool ok = false;
    Quadruped<T> q = ParseURDFtoQuadruped<T>("src/controller/models/go2/go2.urdf",
                                             RobotType::MINI_CHEETAH, &ok);
    if (!ok) std::exit(2);
    return q;
  }();
  const RobotState<T> state{s.orientation.cast<T>(), s.position.cast<T>(),
                            s.omega_body.cast<T>(),  s.v_body.cast<T>(),
                            s.q.cast<T>(),           s.qd.cast<T>()};
  const Dynamics<T> dynamics = dynamicsAt(quad, state);
  const auto out = ula::core::contactConsistentForces<T>(
      state, dynamics, tau_d.cast<T>(), torque.cast<T>(), v_dot.cast<T>(),
      contact.cast<T>());
  Eigen::VectorXd ours(27), theirs(27);
  for (int leg = 0; leg < 4; ++leg) {
    ours.segment<3>(3 * leg) = out.foot[leg].template cast<double>();
  }
  ours.segment<3>(12) = out.body.template cast<double>();
  ours.tail<12>() = out.joint_acceleration.template cast<double>();
  theirs << x.segment<12>(6), x.segment<3>(3), x.tail<12>();
  return (ours.head<15>() - theirs.head<15>()).norm() / theirs.head<15>().norm() +
         (ours.tail<12>() - theirs.tail<12>()).norm() / theirs.tail<12>().norm();
}

// Random states with the feet below the hips, every set of feet on the ground.
void testAgainstStackedSystem() {
  std::mt19937 rng(2);
  auto uniform = [&](double low, double high) {
    return std::uniform_real_distribution<double>(low, high)(rng);
  };
  const Quadruped<double> quad = parseGo2();
  double worst_double = 0, worst_float = 0, smallest = 1e9;
  for (int trial = 0; trial < 160; ++trial) {
    RobotState<double> s;
    s.orientation = ori::rpyToQuat(
        Vec3<double>(uniform(-1, 1), uniform(-1, 1), uniform(-3, 3)));
    s.position = Vec3<double>(uniform(-5, 5), uniform(-5, 5), 0.3);
    for (int i = 0; i < 3; ++i) {
      s.omega_body[i] = uniform(-4, 4);
      s.v_body[i] = uniform(-3, 3);
    }
    for (int leg = 0; leg < 4; ++leg) {
      s.q.segment<3>(3 * leg) << uniform(-0.8, 0.8), uniform(0.2, 1.4), uniform(-2.4, -0.84);
    }
    Vec18<double> tau_d, v_dot;
    Vec12<double> torque;
    for (int i = 0; i < 12; ++i) {
      s.qd[i] = uniform(-10, 10);
      torque[i] = uniform(-23, 23);
    }
    for (int i = 0; i < 18; ++i) {
      tau_d[i] = uniform(-60, 60);
      v_dot[i] = uniform(-80, 80);
    }
    Vec4<double> contact;
    for (int leg = 0; leg < 4; ++leg) contact[leg] = (trial >> leg) & 1 ? 0.7 : 0.0;
    const Dynamics<double> d = dynamicsAt(quad, s);
    Eigen::VectorXd x;
    smallest = std::min(smallest, solveStacked(s, d, tau_d, torque, v_dot, contact, x));
    worst_double = std::max(worst_double, relativeError<double>(s, tau_d, torque, v_dot, contact, x));
    worst_float = std::max(worst_float, relativeError<float>(s, tau_d, torque, v_dot, contact, x));
  }
  check(smallest > 0.02, "stacked system: smallest singular value", smallest);
  check(worst_double < 1e-8, "one solve vs the stacked system, double (max rel err)", worst_double);
  check(worst_float < 2e-3, "one solve vs the stacked system, float (max rel err)", worst_float);
}

// A leg that swings back until its foot is as high as its hip, and further.
void testSingularLeg() {
  const Quadruped<double> quad = parseGo2();
  RobotState<double> s = moving();
  int singular = 0, steps = 0;
  double largest = 0;
  for (double hip = -0.9; hip < 0; hip += 0.0005, ++steps) {
    s.q.segment<3>(3) << 0.1, hip, -2.14;
    const Dynamics<double> d = dynamicsAt(quad, s);
    if (!ula::core::legIsSingular<double>(d, 1)) continue;
    ++singular;
    const auto out = ula::core::contactConsistentForces<double>(
        s, d, Vec18<double>::Constant(20), Vec12<double>::Constant(5),
        Vec18<double>::Constant(10), Vec4<double>::Ones());
    if (out.foot[1].norm() != 0) singular = steps + 1;
    largest = std::max({largest, out.body.norm(), out.foot[0].norm(),
                        out.foot[2].norm(), out.foot[3].norm()});
  }
  check(singular > 0 && singular < steps / 4, "singular leg: poses found", singular);
  check(largest < 2000, "singular leg: largest other force [N]", largest);
}

}  // namespace

int main() {
  testBodyCentreJacobian();
  testStaticStance();
  testAgainstStackedSystem();
  testSingularLeg();
  if (g_failures) {
    std::cout << g_failures << " check(s) failed" << std::endl;
    return 1;
  }
  return 0;
}
