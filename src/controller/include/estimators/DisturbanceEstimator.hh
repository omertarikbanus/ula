/*
 * Ground force on each foot and external force on the body from one large
 * least-squares solve. After Ozden et al., "Contact Consistent Disturbance
 * Estimation for Quadruped Robots", CASE 2024. From WBIC::_GetDisturbance,
 * which was ported from demir-locomotion-sofware (acf2456). CPU only.
 */

#ifndef ULA_ESTIMATORS_DISTURBANCE_ESTIMATOR_HH
#define ULA_ESTIMATORS_DISTURBANCE_ESTIMATOR_HH

#include "control/core/dynamics.hh"

namespace ula::core {

template <class T>
class DisturbanceEstimator {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  // tau_d is that of updateForceObserver() at the same tick. Feet with
  // contact_state > 0 are taken as fixed on the ground.
  // Returns 0-11: foot forces (world), 12-14: force on the body.
  Eigen::Matrix<T, 15, 1> solve(const RobotState<T>& state,
                                const Dynamics<T>& dynamics,
                                const Vec18<T>& tau_d,
                                const Vec12<T>& measured_torque,
                                const Vec4<T>& contact_state);

  // Joint accelerations of the last solve, zero before the first.
  const Vec12<T>& jointAcc() const { return _joint_acc; }

  // Minimum-norm least-squares solution of A x = b with 30 unknowns. Singular
  // values up to 0.001 count as zero.
  static DVec<T> solveDisturbanceSystem(const DMat<T>& A, const DVec<T>& b);

 private:
  static constexpr int kWindow = 150;

  Vec18<T> _qdd = Vec18<T>::Zero();  // filtered
  Eigen::Matrix<T, 30, 1> _solution = Eigen::Matrix<T, 30, 1>::Zero();
  Vec12<T> _joint_acc = Vec12<T>::Zero();
  Eigen::Matrix<T, 3, kWindow> _body_force =
      Eigen::Matrix<T, 3, kWindow>::Zero();
  int _next = 0;  // column of _body_force
};

}  // namespace ula::core

#endif  // ULA_ESTIMATORS_DISTURBANCE_ESTIMATOR_HH
