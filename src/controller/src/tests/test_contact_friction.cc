/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include <cmath>
#include <iostream>
#include <string>

#include "control/ControlParams.hh"
#include "controllers/wbc/WBC_Ctrl/ContactSet/SingleContact.hpp"
#include "dynamics/FloatingBaseModel.h"

// Exposes the protected friction-cone matrix for assertion.
template <typename T>
class TestableContact : public SingleContact<T> {
 public:
  TestableContact(const FloatingBaseModel<T>* robot, int pt)
      : SingleContact<T>(robot, pt) {}
  const DMat<T>& coneMatrix() const { return this->Uf_; }
};

namespace {

// assert() compiles to a no-op under the -DNDEBUG this project's Release
// build carries, so checks here must not depend on it. checkNear reports to
// stderr and tallies failures instead; the test fails via a non-zero exit
// code checked in main(), which ctest sees regardless of NDEBUG.
int g_failures = 0;

void checkNear(double actual, double expected, double tol,
               const std::string& desc) {
  if (std::fabs(actual - expected) >= tol) {
    std::cerr << "CHECK failed: " << desc << " (actual=" << actual
               << ", expected=" << expected << ")" << std::endl;
    ++g_failures;
  }
}

}  // namespace

int main() {
  const double kTol = 1e-9;

  // The default must be the shared value, not the legacy 0.12.
  quadruped::MIT_UserParameters params;
  checkNear(params.contact_mu, 0.45, kTol, "MIT_UserParameters().contact_mu");

  FloatingBaseModel<double> model;
  TestableContact<double> contact(&model, 0);

  // Rows 1..4 encode |Fx| <= mu*Fz and |Fy| <= mu*Fz; column 2 holds mu.
  contact.setMu(0.45);
  for (int row = 1; row <= 4; ++row) {
    checkNear(contact.coneMatrix()(row, 2), 0.45, kTol,
              "coneMatrix(" + std::to_string(row) + ", 2) after setMu(0.45)");
  }

  // setMu must overwrite, not accumulate.
  contact.setMu(0.6);
  for (int row = 1; row <= 4; ++row) {
    checkNear(contact.coneMatrix()(row, 2), 0.6, kTol,
              "coneMatrix(" + std::to_string(row) + ", 2) after setMu(0.6)");
  }

  // The normal-force rows are untouched by mu.
  checkNear(contact.coneMatrix()(0, 2), 1.0, kTol, "coneMatrix(0, 2)");
  checkNear(contact.coneMatrix()(5, 2), -1.0, kTol, "coneMatrix(5, 2)");

  if (g_failures > 0) {
    std::cerr << "test_contact_friction: FAIL (" << g_failures
               << " check(s) failed)" << std::endl;
    return 1;
  }

  std::cout << "test_contact_friction: PASS" << std::endl;
  return 0;
}
