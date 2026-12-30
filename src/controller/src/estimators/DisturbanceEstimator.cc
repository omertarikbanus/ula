/*
 * After Ozden et al., "Contact Consistent Disturbance Estimation for Quadruped
 * Robots", CASE 2024. From WBIC::_GetDisturbance, which was ported from
 * demir-locomotion-sofware (acf2456). Changes of that port: the body-centre
 * contact Jacobian is built here, and the original's accelerometer input, which
 * its solve no longer read, is left out.
 */

#include "estimators/DisturbanceEstimator.hh"

#include <Eigen/Eigenvalues>

namespace ula::core {

// The normal equations M = A^T A are formed and eigendecomposed in double so
// the squared cutoff (1e-6) stays well above double precision (~1e-16).
template <class T>
DVec<T> DisturbanceEstimator<T>::solveDisturbanceSystem(const DMat<T>& A,
                                                        const DVec<T>& b) {
  constexpr double kSigmaThreshSq = 0.001 * 0.001;
  const Eigen::Matrix<double, Eigen::Dynamic, 30> Ad =
      A.template cast<double>();
  const Eigen::VectorXd bd = b.template cast<double>();
  Eigen::Matrix<double, 30, 30> M;
  M.setZero();
  M.selfadjointView<Eigen::Lower>().rankUpdate(Ad.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 30, 30>> eig(M);
  const Eigen::Matrix<double, 30, 1>& evals = eig.eigenvalues();
  const Eigen::Matrix<double, 30, 30>& V = eig.eigenvectors();
  Eigen::Matrix<double, 30, 1> inv_evals;
  for (int i = 0; i < 30; ++i) {
    inv_evals(i) = evals(i) > kSigmaThreshSq ? 1.0 / evals(i) : 0.0;
  }
  const Eigen::Matrix<double, 30, 1> x =
      V * (inv_evals.asDiagonal() * (V.transpose() * (Ad.transpose() * bd)));
  return x.template cast<T>();
}

template <class T>
Eigen::Matrix<T, 15, 1> DisturbanceEstimator<T>::solve(
    const RobotState<T>& state, const Dynamics<T>& dynamics,
    const Vec18<T>& tau_d, const Vec12<T>& measured_torque,
    const Vec4<T>& contact_state) {
  Vec18<T> est_tau = Vec18<T>::Zero();
  est_tau.template tail<12>() = measured_torque;

  // Estimate qdd: A^-1 (tau_d + tau - g - b), paper eq. (19), then a
  // first-order filter.
  const Vec18<T> qdd = dynamics.mass_inverse * ((tau_d + est_tau) -
                                                dynamics.gravity -
                                                dynamics.coriolis);
  _qdd = _qdd * T(0.6) + T(0.4) * qdd;

  // Jacobian of the base (angular and linear, world frame), then of the feet.
  const Mat3<T> to_world =
      rotationFromQuat<T>(state.orientation).transpose();
  Mat18<T> JC_bar = Mat18<T>::Zero();
  JC_bar.template block<3, 3>(0, 0) = to_world;
  JC_bar.template block<3, 3>(3, 3) = to_world;
  int contacts = 0;
  for (int leg = 0; leg < kLegs; ++leg) {
    JC_bar.template block<3, 18>(6 + 3 * leg, 0) = dynamics.foot_jacobian[leg];
    if (contact_state[leg] > 0) ++contacts;
  }

  // Contact-consistent dynamics of the feet on the ground, eq. (11)-(15).
  DMat<T> A_sub = DMat<T>::Zero(3 * contacts, 18);
  DVec<T> Tau_sub = DVec<T>::Zero(3 * contacts);
  int row = 0;
  for (int leg = 0; leg < kLegs; ++leg) {
    if (!(contact_state[leg] > 0)) continue;
    const Eigen::Matrix<T, 3, 18> J_Ainv =
        dynamics.foot_jacobian[leg] * dynamics.mass_inverse;
    A_sub.template block<3, 18>(row, 0) = J_Ainv * JC_bar.transpose();
    Tau_sub.template segment<3>(row) =
        -J_Ainv * (est_tau - dynamics.coriolis - dynamics.gravity) -
        dynamics.foot_bias[leg];
    row += 3;
  }

  // Augmented system, eq. (21), for the 18 forces and 12 joint accelerations:
  // [Jf, 0; Asub_i, 0; ... ; -Jf, M_j; 0, I_12x12]
  const int sub = 3 * contacts;
  DMat<T> A_con = DMat<T>::Zero(18 + sub + 18 + 12, 18 + 12);
  A_con.block(0, 0, 18, 18) = JC_bar.transpose();
  A_con.block(18, 0, sub, 18) = A_sub;
  A_con.block(18 + sub, 0, 18, 18) = -JC_bar.transpose();
  A_con.block(18 + sub, 18, 18, 12) = dynamics.mass.block(0, 6, 18, 12);
  A_con.block(36 + sub, 18, 12, 12).setIdentity();

  // [tau_d, T_i, ... , T_b, qdd_j]
  DVec<T> Tau_con = DVec<T>::Zero(18 + sub + 18 + 12);
  Tau_con.segment(0, 18) = tau_d;
  Tau_con.segment(18, sub) = Tau_sub;
  Tau_con.segment(18 + sub, 18) =
      est_tau - dynamics.coriolis - dynamics.gravity -
      dynamics.mass.block(0, 0, 18, 6) * _qdd.template head<6>();
  Tau_con.segment(36 + sub, 12) = _qdd.template tail<12>();

  const DVec<T> solution = solveDisturbanceSystem(A_con, Tau_con);
  _solution = _solution * T(0.85) + solution * T(0.15);  // first-order filter
  _joint_acc = _solution.template tail<12>();

  // The force on the body is also averaged over the last kWindow solves.
  _body_force.col(_next) = _solution.template segment<3>(3);
  _next = (_next + 1) % kWindow;

  Eigen::Matrix<T, 15, 1> forces;
  forces.template head<12>() = _solution.template segment<12>(6);
  forces.template tail<3>() = _body_force.rowwise().sum() / T(kWindow);
  return forces;
}

template class DisturbanceEstimator<double>;
template class DisturbanceEstimator<float>;

}  // namespace ula::core
