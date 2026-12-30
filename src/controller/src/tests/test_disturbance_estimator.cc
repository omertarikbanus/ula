/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// The contact-consistent disturbance estimator (Ozden et al., CASE 2024;
// ula::core::DisturbanceEstimator) against the model's own dynamics:
//  - the body-centre Jacobian built in the estimator against the columns of
//    the model's foot Jacobian for the base's linear velocity;
//  - a static stance with known foot forces and four feet in contact.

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
#include "estimators/DisturbanceEstimator.hh"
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
  ula::core::DisturbanceEstimator<double> estimator;
  DVec<double> est;
  for (int k = 0; k < 2000; ++k) {
    ula::core::updateForceObserver<double>(observer, state, dynamics, tau, 500, 0.002);
    est = estimator.solve(state, dynamics, observer.tau_d, tau, Vec4<double>::Ones());
  }

  double foot_err = 0, fz_sum = 0;
  for (int leg = 0; leg < 4; ++leg) {
    foot_err = std::max(foot_err, (est.segment<3>(3 * leg) - f.segment<3>(3 * leg)).norm());
    fz_sum += est(3 * leg + 2);
    std::cout << "     leg " << leg << " est " << est.segment<3>(3 * leg).transpose()
              << "  true " << f.segment<3>(3 * leg).transpose() << std::endl;
  }
  std::cout << "     body force est " << est.tail<3>().transpose() << std::endl;
  const double weight = grav(5);  // base z row of g = m g in body coordinates
  check(std::abs(fz_sum + est(14) - weight) < 0.02 * weight,
        "static: sum foot Fz + body Fz vs weight " + std::to_string(weight),
        fz_sum + est(14));
  check(foot_err < 0.05 * weight / 4, "static: max foot force error [N]", foot_err);
  check(est.tail<3>().norm() < 0.02 * weight, "static: body force [N]",
        est.tail<3>().norm());
  check(estimator.jointAcc().norm() < 1e-3, "static: joint acc",
        estimator.jointAcc().norm());
}

void buildAugmentedSystem(float knee, DMat<float>& A_con,
                          DVec<float>& Tau_con) {
  bool ok = false;
  Quadruped<float> quad = ParseURDFtoQuadruped<float>(
      "src/controller/models/go2/go2.urdf", RobotType::MINI_CHEETAH, &ok);
  if (!ok) std::exit(2);

  const RobotState<double> sd = stance(knee);
  const RobotState<float> s{sd.orientation.cast<float>(), sd.position.cast<float>(),
                            sd.omega_body.cast<float>(), sd.v_body.cast<float>(),
                            sd.q.cast<float>(), sd.qd.cast<float>()};
  const Dynamics<float> d = dynamicsAt(quad, s);

  const DMat<float> A = d.mass;
  const DMat<float> Ainv = A.inverse();
  const DVec<float> grav = d.gravity;
  const DVec<float> cori = d.coriolis;

  D3Mat<float> Jc_centre = D3Mat<float>::Zero(3, 18);
  Jc_centre.block(0, 3, 3, 3) =
      ori::quaternionToRotationMatrix(s.orientation).transpose();
  DMat<float> Jc_body = DMat<float>::Zero(6, 18);
  Jc_body.block(0, 0, 3, 3) = Jc_centre.block(0, 3, 3, 3);
  Jc_body.block(3, 0, 3, 18) = Jc_centre;

  DMat<float> JC_bar(18, 18);
  JC_bar << Jc_body, d.foot_jacobian[0], d.foot_jacobian[1], d.foot_jacobian[2],
      d.foot_jacobian[3];

  DMat<float> A_sub = DMat<float>::Zero(12, 18);
  DVec<float> Tau_sub = DVec<float>::Zero(12);
  DVec<float> est_tau = DVec<float>::Zero(18);
  est_tau.tail(12) = grav.tail(12);
  for (int leg = 0; leg < 4; ++leg) {
    const D3Mat<float>& Jc_foot = d.foot_jacobian[leg];
    A_sub.block(leg * 3, 0, 3, 18) = Jc_foot * Ainv * JC_bar.transpose();
    Tau_sub.block(leg * 3, 0, 3, 1) = -Jc_foot * Ainv * (est_tau - cori - grav);
  }

  A_con = DMat<float>::Zero(60, 30);
  A_con.block(0, 0, 18, 18) = JC_bar.transpose();
  A_con.block(18, 0, 12, 18) = A_sub;
  A_con.block(30, 0, 18, 18) = -JC_bar.transpose();
  A_con.block(30, 18, 18, 12) = A.block(0, 6, 18, 12);
  A_con.block(48, 18, 12, 12).setIdentity();

  DVec<float> tau_del = DVec<float>::LinSpaced(18, -5.f, 5.f);
  DVec<float> Est_qddot = Ainv * ((tau_del + est_tau) - grav - cori);
  Tau_con = DVec<float>::Zero(60);
  Tau_con.block(0, 0, 18, 1) = tau_del;
  Tau_con.block(18, 0, 12, 1) = Tau_sub;
  Tau_con.block(30, 0, 18, 1) =
      est_tau - cori - grav - A.block(0, 0, 18, 6) * Est_qddot.block(0, 0, 6, 1);
  Tau_con.block(48, 0, 12, 1) = Est_qddot.block(6, 0, 12, 1);
}

void testDisturbanceSolveAgreement() {
  constexpr double kCutoff = 0.001;
  // Float singular values can shift by ~few * eps_f * sigma_max (~1e-6);
  // skip a case only if a singular value falls within this band of 0.001.
  constexpr double kRoundingBand = 5e-6;
  constexpr double kRelTol = 1e-3;

  auto compare_one = [&](const DMat<float>& A, const DVec<float>& b,
                         bool& skipped, double& smin_out) -> double {
    Eigen::JacobiSVD<DMat<float>> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const DVec<float>& sv = svd.singularValues();
    smin_out = sv(sv.size() - 1);
    skipped = false;
    for (int i = 0; i < sv.size(); ++i) {
      if (std::abs(static_cast<double>(sv(i)) - kCutoff) <= kRoundingBand) {
        skipped = true;
        return 0.0;
      }
    }
    svd.setThreshold(kCutoff / sv(0));
    const DVec<float> x_ref = svd.solve(b);
    const DVec<float> x_sol =
        ula::core::DisturbanceEstimator<float>::solveDisturbanceSystem(A, b);
    const double denom = std::max(1e-12, static_cast<double>(x_ref.norm()));
    return static_cast<double>((x_sol - x_ref).norm()) / denom;
  };

  for (const auto& [label, knee] :
       std::vector<std::pair<std::string, float>>{
           {"typical standing (knee=-1.5)", -1.5f},
           {"nearly straight knee (knee=-0.02)", -0.02f}}) {
    DMat<float> A_con;
    DVec<float> Tau_con;
    buildAugmentedSystem(knee, A_con, Tau_con);
    bool skipped = false;
    double smin = 0.0;
    const double rel = compare_one(A_con, Tau_con, skipped, smin);
    if (skipped) {
      std::cout << "skip solve vs SVD " << label
                << ": singular value within float rounding of 0.001 (smin="
                << smin << ")" << std::endl;
    } else {
      check(rel <= kRelTol,
            "solve vs SVD " + label + " (smin=" +
                std::to_string(smin) + ", rel err)",
            rel);
    }
  }

  std::mt19937 rng(2);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  constexpr int kRows = 60, kCols = 30, kTrials = 25;
  for (double smin_target : {0.0, 1e-5, 3e-4, 6e-4, 9e-4, 1.5e-3, 1e-2}) {
    double worst = 0.0;
    int skipped_count = 0;
    for (int t = 0; t < kTrials; ++t) {
      Eigen::MatrixXd Ud = Eigen::MatrixXd::NullaryExpr(
          kRows, kCols, [&]() { return normal(rng); });
      Ud = Eigen::HouseholderQR<Eigen::MatrixXd>(Ud).householderQ() *
           Eigen::MatrixXd::Identity(kRows, kCols);
      Eigen::MatrixXd Vd = Eigen::MatrixXd::NullaryExpr(
          kCols, kCols, [&]() { return normal(rng); });
      Vd = Eigen::HouseholderQR<Eigen::MatrixXd>(Vd).householderQ();
      Eigen::VectorXd s(kCols);
      for (int i = 0; i < kCols; ++i) s[i] = 0.1 + uniform(rng) * 2.9;
      s[kCols - 1] = smin_target;
      const DMat<float> A = (Ud * s.asDiagonal() * Vd.transpose()).cast<float>();
      const DVec<float> b = DVec<float>::NullaryExpr(
          kRows, [&]() { return static_cast<float>(5.0 * normal(rng)); });
      bool skipped = false;
      double smin_actual = 0.0;
      const double rel = compare_one(A, b, skipped, smin_actual);
      if (skipped) {
        ++skipped_count;
      } else {
        worst = std::max(worst, rel);
      }
    }
    if (skipped_count > 0) {
      std::cout << "     synthetic sigma_min=" << smin_target << ": skipped "
                << skipped_count << "/" << kTrials
                << " near 0.001 float rounding" << std::endl;
    }
    check(worst <= kRelTol,
          "solve vs SVD synthetic sigma_min=" +
              std::to_string(smin_target) + " (max rel err)",
          worst);
  }
}

}  // namespace

int main() {
  testBodyCentreJacobian();
  testStaticStance();
  testDisturbanceSolveAgreement();
  if (g_failures) {
    std::cout << g_failures << " check(s) failed" << std::endl;
    return 1;
  }
  return 0;
}
