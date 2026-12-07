/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

// Port of the contact-consistent disturbance estimator (Ozden et al., CASE
// 2024; WBIC::_GetDisturbance) against the model's own dynamics:
//  - the ported Coriolis matrix C: C nu against generalizedCoriolisForce(),
//    and Mdot against C + C^T;
//  - the body-centre Jacobian built in _GetDisturbance against the model's
//    Jacobian of a contact point at the base origin;
//  - a static stance with known foot forces and four feet in contact.

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "controllers/wbc/ContactSpec.hpp"
#include "controllers/wbc/WBC_Ctrl/ContactSet/SingleContact.hpp"
#include "controllers/wbc/WBIC/WBIC.hpp"
#include "dynamics/ParseURDFtoQuadruped.h"
#include "dynamics/Quadruped.h"
#include "math/orientation_tools.h"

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

FBModelState<double> stance(double knee) {
  FBModelState<double> s;
  s.bodyOrientation << 1, 0, 0, 0;
  s.bodyPosition.setZero();
  s.bodyVelocity.setZero();
  s.q = DVec<double>::Zero(12);
  s.qd = DVec<double>::Zero(12);
  for (int leg = 0; leg < 4; ++leg) s.q.segment<3>(3 * leg) << 0.0, 0.8, knee;
  return s;
}

FBModelState<double> moving() {
  FBModelState<double> s = stance(-1.5);
  s.bodyOrientation = ori::rpyToQuat(Vec3<double>(0.1, -0.2, 0.3));
  s.bodyVelocity << 0.4, -0.3, 0.5, 0.6, -0.2, 0.1;
  for (int j = 0; j < 12; ++j) {
    s.q(j) += 0.05 * j - 0.3;
    s.qd(j) = std::sin(1.3 * j) * 3.0;
  }
  return s;
}

void testCoriolisMatrix() {
  FloatingBaseModel<double> model = parseGo2().buildModel();
  const FBModelState<double> s = moving();
  model.setState(s);
  const DVec<double> cqd = model.generalizedCoriolisForce();
  model.getCoriolisMatrix();
  DVec<double> nu(18);
  nu << s.bodyVelocity, s.qd;
  const double err = (model._C * nu - cqd).norm();
  check(err < 1e-6 * std::max(1.0, cqd.norm()),
        "C nu vs generalizedCoriolisForce (|err|, |Cqd| = " +
            std::to_string(cqd.norm()) + ")",
        err);

  // M depends on the joint angles only (body coordinates). The Mdot check
  // fails with the ported C: see the known-issue note at the base row in
  // FloatingBaseModel::getCoriolisMatrix.
  const double eps = 1e-6;
  FBModelState<double> sp = s, sm = s;
  sp.q += eps * s.qd;
  sm.q -= eps * s.qd;
  model.setState(sp);
  const DMat<double> Mp = model.massMatrix();
  model.setState(sm);
  const DMat<double> Mm = model.massMatrix();
  const DMat<double> Mdot = (Mp - Mm) / (2 * eps);
  model.setState(s);
  model.generalizedCoriolisForce();
  model.getCoriolisMatrix();
  const double skew = (Mdot - model._C - model._C.transpose()).norm();
  std::cout << "     |(Mdot - C - C^T) nu| = "
            << ((Mdot - model._C - model._C.transpose()) * nu).norm()
            << ", |Mdot nu| = " << (Mdot * nu).norm() << std::endl;
  check(skew < 1e-4 * std::max(1.0, Mdot.norm()),
        "Mdot vs C + C^T (|err|, |Mdot| = " + std::to_string(Mdot.norm()) + ")",
        skew);
}

void testBodyCentreJacobian() {
  FloatingBaseModel<double> model = parseGo2().buildModel();
  const int k = model.addGroundContactPoint(5, Vec3<double>::Zero());
  const FBModelState<double> s = moving();
  model.setState(s);
  model.contactJacobians();
  D3Mat<double> J = D3Mat<double>::Zero(3, 18);
  J.block(0, 3, 3, 3) =
      ori::quaternionToRotationMatrix(s.bodyOrientation).transpose();
  check((model._Jc[k] - J).norm() < 1e-12,
        "body-centre Jacobian [0, R, 0] vs model", (model._Jc[k] - J).norm());
}

// Robot at rest, four feet in contact; joint torques hold the minimum-norm
// foot forces that balance gravity. No external force on the body.
void testStaticStance() {
  Quadruped<double> quad = parseGo2();
  FloatingBaseModel<double> model = quad.buildModel();
  const FBModelState<double> s = stance(-1.5);
  model.setState(s);
  model.contactJacobians();
  const DMat<double> A = model.massMatrix();
  const DVec<double> grav = model.generalizedGravityForce();
  const DVec<double> cori = model.generalizedCoriolisForce();
  model.getCoriolisMatrix();

  Eigen::Matrix<double, 6, 12> Jb;
  for (int leg = 0; leg < 4; ++leg) {
    Jb.block<6, 3>(0, 3 * leg) =
        model._Jc[model._footIndicesGC[leg]].leftCols<6>().transpose();
  }
  const Eigen::Matrix<double, 12, 1> f =
      Jb.completeOrthogonalDecomposition().solve(grav.head<6>());
  DVec<double> tau = grav.tail(12);
  for (int leg = 0; leg < 4; ++leg) {
    tau -= model._Jc[model._footIndicesGC[leg]].rightCols<12>().transpose() *
           f.segment<3>(3 * leg);
  }

  std::vector<SingleContact<double>*> contacts;
  const size_t feet[4] = {linkID::FR, linkID::FL, linkID::HR, linkID::HL};
  for (int leg = 0; leg < 4; ++leg) {
    auto* c = new SingleContact<double>(&model, feet[leg]);
    c->foot_id = leg;
    c->UpdateContactSpec();
    contacts.push_back(c);
  }
  std::vector<ContactSpec<double>*> contact_list(contacts.begin(),
                                                 contacts.end());
  std::vector<Task<double>*> task_list;
  WBIC<double> wbic(18, &contact_list, &task_list);
  wbic.UpdateSetting(A, A.inverse(), cori, grav);

  DVec<double> est;
  for (int k = 0; k < 2000; ++k) est = wbic._GetDisturbance(tau, model, 0.002);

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
  check(wbic.disturbanceJointAcc().norm() < 1e-3, "static: joint acc",
        wbic.disturbanceJointAcc().norm());
  for (auto* c : contacts) delete c;
}

void buildAugmentedSystem(float knee, DMat<float>& A_con,
                          DVec<float>& Tau_con) {
  bool ok = false;
  Quadruped<float> quad = ParseURDFtoQuadruped<float>(
      "src/controller/models/go2/go2.urdf", RobotType::MINI_CHEETAH, &ok);
  if (!ok) std::exit(2);
  FloatingBaseModel<float> model = quad.buildModel();

  FBModelState<float> s;
  s.bodyOrientation << 1.f, 0.f, 0.f, 0.f;
  s.bodyPosition.setZero();
  s.bodyVelocity.setZero();
  s.q = DVec<float>::Zero(12);
  s.qd = DVec<float>::Zero(12);
  for (int leg = 0; leg < 4; ++leg) s.q.segment<3>(3 * leg) << 0.f, 0.8f, knee;
  model.setState(s);
  model.contactJacobians();

  const DMat<float> A = model.massMatrix();
  const DMat<float> Ainv = A.inverse();
  const DVec<float> grav = model.generalizedGravityForce();
  const DVec<float> cori = model.generalizedCoriolisForce();

  D3Mat<float> Jc_centre = D3Mat<float>::Zero(3, 18);
  Jc_centre.block(0, 3, 3, 3) =
      ori::quaternionToRotationMatrix(s.bodyOrientation).transpose();
  DMat<float> Jc_body = DMat<float>::Zero(6, 18);
  Jc_body.block(0, 0, 3, 3) = Jc_centre.block(0, 3, 3, 3);
  Jc_body.block(3, 0, 3, 18) = Jc_centre;

  DMat<float> JC_bar(18, 18);
  JC_bar << Jc_body, model._Jc[model._footIndicesGC[0]],
      model._Jc[model._footIndicesGC[1]], model._Jc[model._footIndicesGC[2]],
      model._Jc[model._footIndicesGC[3]];

  DMat<float> A_sub = DMat<float>::Zero(12, 18);
  DVec<float> Tau_sub = DVec<float>::Zero(12);
  DVec<float> est_tau = DVec<float>::Zero(18);
  est_tau.tail(12) = grav.tail(12);
  for (int leg = 0; leg < 4; ++leg) {
    const D3Mat<float>& Jc_foot = model._Jc[model._footIndicesGC[leg]];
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
    Eigen::JacobiSVD<DMat<float>> svd(A);
    const DVec<float>& sv = svd.singularValues();
    smin_out = sv(sv.size() - 1);
    skipped = false;
    for (int i = 0; i < sv.size(); ++i) {
      if (std::abs(static_cast<double>(sv(i)) - kCutoff) <= kRoundingBand) {
        skipped = true;
        return 0.0;
      }
    }
    DMat<float> A_inv;
    pseudoInverse(A, kCutoff, A_inv);
    const DVec<float> x_ref = A_inv * b;
    const DVec<float> x_sol = WBIC<float>::solveDisturbanceSystem(A, b);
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
      std::cout << "skip solve vs pseudoInverse " << label
                << ": singular value within float rounding of 0.001 (smin="
                << smin << ")" << std::endl;
    } else {
      check(rel <= kRelTol,
            "solve vs pseudoInverse " + label + " (smin=" +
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
          "solve vs pseudoInverse synthetic sigma_min=" +
              std::to_string(smin_target) + " (max rel err)",
          worst);
  }
}

}  // namespace

int main() {
  testCoriolisMatrix();
  testBodyCentreJacobian();
  testStaticStance();
  testDisturbanceSolveAgreement();
  if (g_failures) {
    std::cout << g_failures << " check(s) failed" << std::endl;
    return 1;
  }
  return 0;
}
