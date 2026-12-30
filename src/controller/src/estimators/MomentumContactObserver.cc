/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "estimators/MomentumContactObserver.hh"

#include <cmath>

namespace quadruped {

MomentumContactObserver::MomentumContactObserver(
    const ula::core::RobotModel<double>& model)
    : _model(model) {
  for (auto& f : _f) f.setZero();
}

bool MomentumContactObserver::update(const Input& in, double dt) {
  ula::core::RobotState<double> state;
  state.orientation = in.orientation;
  state.position.setZero();  // enters none of M, c, g or the Jacobians
  state.omega_body = in.omegaBody;
  state.v_body = in.vBody;
  state.q = in.q;
  state.qd = in.qd;
  ula::core::Dynamics<double> dynamics;
  if (!ula::core::computeDynamics<double>(_model, state, dynamics) ||
      !in.tau.allFinite()) {
    _seeded = false;
    return false;
  }

  const Mat18& M = dynamics.mass;
  Vec18 nu;
  nu << in.omegaBody, in.vBody, in.qd;
  const Vec18 b = -(dynamics.gravity + dynamics.coriolis);

  if (_seeded) {
    const Vec18 nu_bar = 0.5 * (nu + _nu_prev);
    Vec18 b_bar = 0.5 * (b + _b_prev) + (M - _M_prev) / dt * nu_bar;
    // The measured torque is the one held over the step that just ended.
    b_bar.tail<12>() += in.tau;
    const Vec18 p_dot = (M * nu - _M_prev * _nu_prev) / dt;
    const double a = std::exp(-2.0 * M_PI * kCutoffHz * dt);
    _r = a * _r + (1.0 - a) * (p_dot - b_bar);
  } else {
    _r.setZero();
  }
  _M_prev = M;
  _nu_prev = nu;
  _b_prev = b;
  const bool was_seeded = _seeded;
  _seeded = true;

  // Damped least squares, f = (J J^T + l^2 I)^-1 J r_leg: bounded at a
  // straight knee (e.g. at spawn), where J is singular.
  constexpr double kDamping = 1e-3;  // m
  for (int leg = 0; leg < 4; ++leg) {
    const Eigen::Matrix3d J =
        dynamics.foot_jacobian[leg].block<3, 3>(0, 6 + 3 * leg);
    const Eigen::Matrix3d JJt =
        J * J.transpose() + kDamping * kDamping * Eigen::Matrix3d::Identity();
    _f[leg] = JJt.ldlt().solve(J * _r.segment<3>(6 + 3 * leg));
  }
  return was_seeded;
}

}  // namespace quadruped
