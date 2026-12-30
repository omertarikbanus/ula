/*
 * External force on the robot from its momentum, and the ground's force on each
 * foot. After Ozden et al., "Contact Consistent Disturbance Estimation for
 * Quadruped Robots", CASE 2024. From WBIC::_GetDisturbance, which was ported
 * from demir-locomotion-sofware (acf2456).
 */

#ifndef ULA_CONTROL_CORE_FORCE_OBSERVER_HH
#define ULA_CONTROL_CORE_FORCE_OBSERVER_HH

#include "control/core/dynamics.hh"

namespace ula::core {

template <class T>
struct ForceObserverState {
  Vec18<T> tau_d = Vec18<T>::Zero();  // generalised external force
  Vec18<T> previous_momentum = Vec18<T>::Zero();
};

// Momentum observer, paper eq. (6). dt is the controller period in s. Written
// without the paper's beta = (1 - gamma) / (gamma dt), which cancels. A NaN
// stays in the state: skip the call if computeDynamics() returned false.
template <class T>
ULA_HD void updateForceObserver(ForceObserverState<T>& observer,
                                const RobotState<T>& state,
                                const Dynamics<T>& dynamics,
                                const Vec12<T>& measured_torque,
                                T cutoff_rad_s, T dt) {
  Vec18<T> v, torque;
  v.template head<3>() = state.omega_body;
  v.template segment<3>(3) = state.v_body;
  v.template tail<12>() = state.qd;
  torque.template head<6>().setZero();
  torque.template tail<12>() = measured_torque;

  const T gamma = T(1) - std::exp(-cutoff_rad_s * dt);
  const Vec18<T> momentum = dynamics.mass.lazyProduct(v);
  observer.tau_d =
      gamma * observer.tau_d +
      (T(1) - gamma) * ((momentum - observer.previous_momentum) / dt - torque -
                        dynamics.coriolis_t_v + dynamics.gravity);
  observer.previous_momentum = momentum;
}

// Bound per component on the forces the policy and the bump reflex see.
constexpr float kForceClampN = 500.0f;

// The ground's force f on foot `leg` in the world frame. The foot Jacobian is
// zero outside the base and that leg's joints, so the leg's three rows give
// J^T f = tau_d, whatever the contact schedule says. Components that are not
// finite are zero, the others are limited to +-limit.
template <class T>
ULA_HD Vec3<T> legForce(const Dynamics<T>& dynamics, const Vec18<T>& tau_d,
                        int leg, T limit) {
  const int o = 6 + 3 * leg;
  const Eigen::Matrix<T, 3, 18>& jacobian = dynamics.foot_jacobian[leg];
  const Vec3<T> a = jacobian.col(o), b = jacobian.col(o + 1);
  const Vec3<T> c = jacobian.col(o + 2);
  const Vec3<T> bc = b.cross(c), ca = c.cross(a), ab = a.cross(b);
  const Vec3<T> sum = tau_d[o] * bc + tau_d[o + 1] * ca + tau_d[o + 2] * ab;
  Vec3<T> force = sum / a.dot(bc);
  for (int i = 0; i < 3; ++i) {
    force[i] =
        std::isfinite(force[i]) ? clampTo(force[i], -limit, limit) : T(0);
  }
  return force;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_FORCE_OBSERVER_HH
