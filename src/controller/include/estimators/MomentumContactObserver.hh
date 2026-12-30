/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MOMENTUM_CONTACT_OBSERVER_HH
#define QUADRUPED_MOMENTUM_CONTACT_OBSERVER_HH

#include <Eigen/Dense>

#include "control/core/dynamics.hh"

namespace quadruped {

/**
 * @brief Generalized-momentum observer and per-leg ground force estimate.
 *
 * With nu = [omega_B; v_B; qd] (body coordinates, see dynamics.hh) and
 * u = [0_6; tau]:  M nu_dot + c + g = u + d,  d = sum_i J_i^T f_i + ...
 * For p = M nu, p_dot = u - g - c + Mdot nu + d exactly, so
 *
 *   r_k = a r_{k-1} + (1 - a) [ (p_k - p_{k-1}) / dt - b_bar ],
 *   a = exp(-2 pi f_c dt),
 *   b_bar = mean of (-g - c) over the step + tau_k + (M_k - M_{k-1}) / dt * nu_bar
 *
 * tau_k, the torque measured at step k, is taken as the torque held over the
 * step that just ended (zero-order hold).
 *
 * is d low-pass filtered at f_c Hz. M depends only on the joint angles in body
 * coordinates, so Mdot nu needs no Coriolis matrix and no acceleration.
 *
 * Leg i's three joint rows give J_leg^T f_i = r_leg, solved for the force of
 * the ground on the foot in world coordinates; no contact is assumed.
 */
class MomentumContactObserver {
 public:
  using Vec18 = Eigen::Matrix<double, 18, 1>;
  using Vec12 = Eigen::Matrix<double, 12, 1>;
  using Mat18 = Eigen::Matrix<double, 18, 18>;

  struct Input {
    Eigen::Vector4d orientation = Eigen::Vector4d(1, 0, 0, 0);  // (w, x, y, z)
    Eigen::Vector3d omegaBody = Eigen::Vector3d::Zero();
    Eigen::Vector3d vBody = Eigen::Vector3d::Zero();
    Vec12 q = Vec12::Zero();    // Cheetah leg order, 3 joints per leg
    Vec12 qd = Vec12::Zero();
    Vec12 tau = Vec12::Zero();  // measured joint torque
  };

  static constexpr double kCutoffHz = 40.0;

  explicit MomentumContactObserver(
      const ula::core::RobotModel<double>& model);

  /** The next update() reseeds the filter. */
  void reset() { _seeded = false; }

  /** Advances by dt seconds; returns false while (re)seeding. A non-finite
   *  input is skipped and the next one reseeds. */
  bool update(const Input& in, double dt);

  const Vec18& residual() const { return _r; }
  const Eigen::Vector3d& footForceWorld(int leg) const { return _f[leg]; }

 private:
  ula::core::RobotModel<double> _model;

  bool _seeded = false;
  Mat18 _M_prev = Mat18::Zero();
  Vec18 _nu_prev = Vec18::Zero();
  Vec18 _b_prev = Vec18::Zero();  // -g - c
  Vec18 _r = Vec18::Zero();
  Eigen::Vector3d _f[4];
};

}  // namespace quadruped

#endif  // QUADRUPED_MOMENTUM_CONTACT_OBSERVER_HH
