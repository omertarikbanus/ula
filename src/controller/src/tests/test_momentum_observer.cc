/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// MomentumContactObserver against the model's own dynamics: a static stance
// with known foot forces, and a moving robot integrated from
// M nu_dot + c + g = u + sum J^T f with known foot forces and an unreported
// joint torque, observed at 0.1 ms and at the 2 ms controller rate.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

#include "control/core/dynamics.hh"
#include "control/core/leg.hh"
#include "dynamics/ParseURDFtoQuadruped.h"
#include "estimators/MomentumContactObserver.hh"

using quadruped::MomentumContactObserver;
using ula::core::Dynamics;
using ula::core::RobotModel;
using ula::core::RobotState;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what, double value) {
  std::cout << (ok ? "ok   " : "FAIL ") << what << ": " << value << std::endl;
  if (!ok) ++g_failures;
}

Quadruped<double> parseGo2(bool sphere_foot = false) {
  bool ok = false;
  Quadruped<double> quad = ParseURDFtoQuadruped<double>(
      "src/controller/models/go2/go2.urdf", RobotType::MINI_CHEETAH, &ok,
      sphere_foot);
  if (!ok) std::exit(2);
  return quad;
}

RobotModel<double> buildModel(double gravity_z) {
  RobotModel<double> model = parseGo2().robotModel();
  model.gravity << 0, 0, gravity_z;
  return model;
}

// Stops the test if a result is not finite.
Dynamics<double> dynamicsAt(const RobotModel<double>& model, const RobotState<double>& s) {
  Dynamics<double> d;
  if (!ula::core::computeDynamics(model, s, d)) std::exit(2);
  return d;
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

MomentumContactObserver::Input input(const RobotState<double>& s,
                                     const DVec<double>& tau) {
  MomentumContactObserver::Input in;
  in.orientation = s.orientation;
  in.omegaBody = s.omega_body;
  in.vBody = s.v_body;
  in.q = s.q;
  in.qd = s.qd;
  in.tau = tau;
  return in;
}

// One foot model: the analytic leg kinematics and computeDynamics give the
// same contact point and Jacobian of a point or sphere foot, with the body tilted.
void testFootKinematicsMatch(bool sphere_foot) {
  Quadruped<double> quad = parseGo2(sphere_foot);
  const auto geometry = quad.legGeometry();
  RobotState<double> s = stance(-1.2);
  s.orientation = ori::rpyToQuat(Vec3<double>(0.2, -0.3, 0.5));
  s.position << 0.1, -0.2, 0.3;
  for (int j = 0; j < 12; ++j) s.q(j) += 0.1 * j - 0.5;
  const Dynamics<double> dyn = dynamicsAt(quad.robotModel(), s);
  const Mat3<double> E = ori::quaternionToRotationMatrix(s.orientation);
  const Vec3<double> down = E * Vec3<double>(0, 0, -1);
  double err = 0;
  for (int leg = 0; leg < 4; ++leg) {
    Vec3<double> q = s.q.segment<3>(3 * leg);
    Mat3<double> J;
    Vec3<double> p;
    ula::core::legKinematics(geometry, leg, q, down, p, J);
    const Vec3<double> p_model =
        E * (dyn.foot_position[leg] - s.position) - quad.getHipLocation(leg);
    const Mat3<double> J_model = E * dyn.foot_jacobian[leg].block<3, 3>(0, 6 + 3 * leg);
    err = std::max({err, (p - p_model).norm(), (J - J_model).norm()});
  }
  check(err < 1e-9, "analytic vs model foot point and Jacobian", err);
}

// Static stance: minimum-norm foot forces balancing the base rows, joint
// torques balancing the joint rows. Also checks that the leg Jacobians stay
// well conditioned over the knee range, so the solve's damping is negligible
// there, and that a straight knee (singular, e.g. at spawn) gives finite forces.
void testStatic() {
  const RobotModel<double> model = buildModel(-9.81);
  for (double knee : {-0.84, -1.5, -2.72}) {
    const Eigen::Matrix3d J = dynamicsAt(model, stance(knee)).foot_jacobian[0].block<3, 3>(0, 6);
    check(J.jacobiSvd().singularValues()(2) > 0.05,
          "sigma_min of leg 0 Jacobian at knee " + std::to_string(knee),
          J.jacobiSvd().singularValues()(2));
  }

  const RobotState<double> s = stance(-1.5);
  const Dynamics<double> dyn = dynamicsAt(model, s);
  const DVec<double> g = dyn.gravity;
  Eigen::Matrix<double, 6, 12> Jb;
  for (int leg = 0; leg < 4; ++leg) {
    Jb.block<6, 3>(0, 3 * leg) = dyn.foot_jacobian[leg].leftCols<6>().transpose();
  }
  const Eigen::Matrix<double, 12, 1> f =
      Jb.completeOrthogonalDecomposition().solve(g.head<6>());
  DVec<double> tau = g.tail(12);
  for (int leg = 0; leg < 4; ++leg) {
    tau -= dyn.foot_jacobian[leg].rightCols<12>().transpose() * f.segment<3>(3 * leg);
  }

  MomentumContactObserver straight(model);
  for (int k = 0; k < 3; ++k) straight.update(input(stance(0.0), tau), 0.002);
  check(straight.footForceWorld(0).allFinite(), "straight knee: finite force", 1);

  MomentumContactObserver obs(model);
  for (int k = 0; k < 500; ++k) obs.update(input(s, tau), 0.002);
  double err = 0;
  for (int leg = 0; leg < 4; ++leg) {
    err = std::max(err, (obs.footForceWorld(leg) - f.segment<3>(3 * leg)).norm());
  }
  check(err < 0.05, "static: max foot force error [N]", err);
}

// Zero gravity, so orientation does not enter M, c or g and need not be
// integrated. The plant steps at 0.1 ms with each torque sample held for dt;
// the observer sees the torque applied over the step that just ended. The
// residual is compared with the true disturbance (foot forces plus an
// unreported 1.5 Nm on one joint) passed through the observer's own filter.
void testDynamic(double dt, double force_tol, double residual_tol) {
  const RobotModel<double> plant = buildModel(0.0);
  MomentumContactObserver obs(buildModel(0.0));

  RobotState<double> s = stance(-1.5);
  s.omega_body << 0.3, -0.2, 0.5;
  s.v_body << 0.2, 0.1, -0.1;
  const DVec<double> q0 = s.q;
  // Internal foot forces: no net wrench on the base at the start pose, so the
  // robot is not flung around and the legs stay bent.
  Dynamics<double> dyn = dynamicsAt(plant, s);
  Eigen::Matrix<double, 6, 12> Jb;
  for (int leg = 0; leg < 4; ++leg) {
    Jb.block<6, 3>(0, 3 * leg) = dyn.foot_jacobian[leg].leftCols<6>().transpose();
  }
  Eigen::Matrix<double, 12, 1> f0;
  f0 << 30, -20, 40, -30, 20, 35, 25, 30, 30, -25, -30, 45;
  const Eigen::Matrix<double, 12, 1> fi =
      f0 - Jb.completeOrthogonalDecomposition().solve(Jb * f0);
  Vec3<double> f[4];
  for (int leg = 0; leg < 4; ++leg) f[leg] = fi.segment<3>(3 * leg);
  const int dist_joint = 7;  // leg 2 hip, unreported to the observer
  const double dist_tau = 1.5;

  const double h = 1e-4;
  const int sub = static_cast<int>(std::lround(dt / h));
  const double a = std::exp(-2 * M_PI * MomentumContactObserver::kCutoffHz * dt);
  DVec<double> tau = DVec<double>::Zero(12);
  DVec<double> d_filt = DVec<double>::Zero(18);  // true d through the same filter
  double force_err = 0, residual_err = 0;
  for (int k = 0; k * dt < 0.4; ++k) {
    dyn = dynamicsAt(plant, s);
    DVec<double> d = DVec<double>::Zero(18);
    d(6 + dist_joint) = dist_tau;
    for (int leg = 0; leg < 4; ++leg) d += dyn.foot_jacobian[leg].transpose() * f[leg];
    if (k > 0) obs.update(input(s, tau), dt);  // k == 1 seeds, r stays 0
    if (k > 1) d_filt = a * d_filt + (1 - a) * d;
    if (k * dt > 0.2) {  // filter settled
      for (int leg : {0, 1, 3}) {
        force_err = std::max(force_err, (obs.footForceWorld(leg) - f[leg]).norm());
      }
      residual_err = std::max(residual_err, (obs.residual() - d_filt).norm());
    }

    // Stance-like: PD tracking of a 0.3 rad sinusoid around the start pose,
    // plus joint torques balancing the foot forces.
    for (int j = 0; j < 12; ++j) {
      const double q_des = q0(j) + 0.3 * std::sin(2 * M_PI * (1.0 + 0.3 * j) * k * dt + j);
      tau(j) = 50.0 * (q_des - s.q(j)) - 1.0 * s.qd(j);
    }
    for (int leg = 0; leg < 4; ++leg) {
      tau -= dyn.foot_jacobian[leg].rightCols<12>().transpose() * f[leg];
    }
    for (int i = 0; i < sub; ++i) {
      dyn = dynamicsAt(plant, s);
      DVec<double> gen = -(dyn.gravity + dyn.coriolis);
      gen.tail(12) += tau;
      gen(6 + dist_joint) += dist_tau;
      for (int leg = 0; leg < 4; ++leg) gen += dyn.foot_jacobian[leg].transpose() * f[leg];
      const DVec<double> nudot = dyn.mass.ldlt().solve(gen);
      s.omega_body += h * nudot.head<3>();
      s.v_body += h * nudot.segment<3>(3);
      s.qd += h * nudot.tail(12);
      s.q += h * s.qd;
    }
  }
  const std::string tag = "dynamic dt " + std::to_string(dt) + ": ";
  check(force_err < force_tol, tag + "max foot force error legs 0,1,3 [N]", force_err);
  check(residual_err < residual_tol,
        tag + "max |residual - filtered true disturbance| [N, Nm]", residual_err);
}

}  // namespace

int main() {
  testFootKinematicsMatch(false);
  testFootKinematicsMatch(true);
  testStatic();
  testDynamic(1e-4, 1.0, 0.1);
  testDynamic(2e-3, 2.0, 0.5);
  return g_failures == 0 ? 0 : 1;
}
