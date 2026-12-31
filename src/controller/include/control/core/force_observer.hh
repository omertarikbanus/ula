/*
 * External force on the robot from its momentum, the ground's force on each foot
 * and the force on the body. After Ozden et al., "Contact Consistent Disturbance
 * Estimation for Quadruped Robots", CASE 2024. From WBIC::_GetDisturbance, which
 * was ported from demir-locomotion-sofware (acf2456). Without that code's
 * accelerometer input, which its solve did not read.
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

// Momentum observer, paper eq. (6): a first-order filter with the time constant
// 1 / cutoff_rad_s. dt is the controller period in s. Written without the paper's beta = (1 - gamma) / (gamma dt), which cancels. A NaN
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

  const T gamma = std::exp(-cutoff_rad_s * dt);  // weight of the old value
  const Vec18<T> momentum = dynamics.mass.lazyProduct(v);
  observer.tau_d =
      gamma * observer.tau_d +
      (T(1) - gamma) * ((momentum - observer.previous_momentum) / dt - torque -
                        dynamics.coriolis_t_v + dynamics.gravity);
  observer.previous_momentum = momentum;
}

// Bound per component on the forces the policy and the bump reflex see.
constexpr float kForceClampN = 500.0f;

// The ground's force f on foot `leg` in the world frame, from the generalised
// force on the leg's joints. The foot Jacobian is zero outside the base and that
// leg's joints, so the leg's three rows give J^T f = tau, whatever the contact
// schedule says.
template <class T>
ULA_HD Vec3<T> legRowsForce(const Dynamics<T>& dynamics, const Vec18<T>& tau,
                            int leg) {
  const int o = 6 + 3 * leg;
  const Eigen::Matrix<T, 3, 18>& jacobian = dynamics.foot_jacobian[leg];
  const Vec3<T> a = jacobian.col(o), b = jacobian.col(o + 1);
  const Vec3<T> c = jacobian.col(o + 2);
  const Vec3<T> bc = b.cross(c), ca = c.cross(a), ab = a.cross(b);
  const Vec3<T> sum = tau[o] * bc + tau[o + 1] * ca + tau[o + 2] * ab;
  return sum / a.dot(bc);
}

// True where the force on foot `leg` does not follow from its joint torques: the
// foot is as high as its hip, or the knee is straight.
template <class T>
ULA_HD bool legIsSingular(const Dynamics<T>& dynamics, int leg) {
  const int o = 6 + 3 * leg;
  const Eigen::Matrix<T, 3, 18>& jacobian = dynamics.foot_jacobian[leg];
  const Vec3<T> a = jacobian.col(o), b = jacobian.col(o + 1);
  const Vec3<T> c = jacobian.col(o + 2);
  // The volume of the three columns over that of a box with their lengths. At
  // 0.005 an error of 1 Nm in a torque is about 1,000 N in the force.
  return std::abs(a.dot(b.cross(c))) <= T(0.005) * a.norm() * b.norm() * c.norm();
}

// legRowsForce() of the momentum observer's force. Components that are not
// finite are zero, the others are limited to +-limit.
template <class T>
ULA_HD Vec3<T> legForce(const Dynamics<T>& dynamics, const Vec18<T>& tau_d,
                        int leg, T limit) {
  Vec3<T> force = legRowsForce<T>(dynamics, tau_d, leg);
  for (int i = 0; i < 3; ++i) {
    force[i] =
        std::isfinite(force[i]) ? clampTo(force[i], -limit, limit) : T(0);
  }
  return force;
}

// World frame.
template <class T>
struct ExternalForces {
  Vec3<T> foot[kLegs];  // of the ground on each foot
  Vec3<T> body;         // of anything else on the body
  Vec12<T> joint_acceleration;
};

// The forces that agree best, in the least-squares sense, with all of these: the
// observer's tau_d, the equation of motion, feet with contact_state > 0 that do
// not accelerate, and the joint accelerations in v_dot. This is the stacked
// system of the paper, eq. (21). It is solved for the generalised external force
// y and the joint accelerations a instead of the single forces:
//   y = tau_d,  P y = t,  M_j a - y = r,  a = a_measured
// with P = J M^-1 of the feet on the ground and M_j the joint columns of the
// mass matrix. P M_j is Q, the joint columns of J, so eliminating y leaves two
// small positive definite systems. The force on a singular leg is zero.
template <class T>
ULA_HD ExternalForces<T> contactConsistentForces(
    const RobotState<T>& state, const Dynamics<T>& dynamics,
    const Vec18<T>& tau_d, const Vec12<T>& measured_torque,
    const Vec18<T>& v_dot, const Vec4<T>& contact_state) {
  constexpr int kRows = 3 * kLegs;
  const Mat18<T>& mass = dynamics.mass;
  Vec18<T> drive = -dynamics.coriolis - dynamics.gravity;
  drive.template tail<12>() += measured_torque;
  Vec18<T> r = drive;
  for (int i = 0; i < 6; ++i) r -= mass.col(i) * v_dot[i];

  Eigen::Matrix<T, kRows, 18> p;
  Eigen::Matrix<T, kRows, 12> q;
  Vec12<T> t;
  int rows = 0;
  for (int leg = 0; leg < kLegs; ++leg) {
    if (!(contact_state[leg] > 0)) continue;
    const Eigen::Matrix<T, 3, 18>& jacobian = dynamics.foot_jacobian[leg];
    const Eigen::Matrix<T, 3, 18> block =
        jacobian.lazyProduct(dynamics.mass_inverse);
    p.template block<3, 18>(rows, 0) = block;
    q.template block<3, 12>(rows, 0) = jacobian.template rightCols<12>();
    t.template segment<3>(rows) =
        -(block.lazyProduct(drive)) - dynamics.foot_bias[leg];
    rows += 3;
  }

  // The normal equations: (2 I + P^T P) y - M_j a = b and
  // (I + M_j^T M_j) a - M_j^T y = M_j^T r + a_measured.
  Vec18<T> b = tau_d - r;
  for (int k = 0; k < rows; ++k) b += p.row(k).transpose() * t[k];

  // g becomes 2 I + P P^T and x its inverse times [Q, P b].
  T g[kRows][kRows], x[kRows][13];
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j <= i; ++j) {
      g[i][j] = g[j][i] = p.row(i).dot(p.row(j)) + (i == j ? T(2) : T(0));
    }
    for (int j = 0; j < 12; ++j) x[i][j] = q(i, j);
    x[i][12] = p.row(i).dot(b);
  }
  if (rows > 0) detail::choleskySolve(rows, g, x);

  T h[12][12], a[12][1];
  for (int i = 0; i < 12; ++i) {
    for (int j = 0; j < 12; ++j) {
      T sum = mass.col(6 + i).dot(mass.col(6 + j));
      for (int k = 0; k < rows; ++k) sum += q(k, i) * x[k][j];
      h[i][j] = T(0.5) * sum + (i == j ? T(1) : T(0));
    }
    T sum = mass.col(6 + i).dot(b);
    for (int k = 0; k < rows; ++k) sum -= q(k, i) * x[k][12];
    a[i][0] = T(0.5) * sum + mass.col(6 + i).dot(r) + v_dot[6 + i];
  }
  detail::choleskySolve(12, h, a);

  Vec18<T> y = b;
  for (int j = 0; j < 12; ++j) y += mass.col(6 + j) * a[j][0];
  for (int k = 0; k < rows; ++k) {
    T sum = x[k][12];
    for (int j = 0; j < 12; ++j) sum += x[k][j] * a[j][0];
    y -= p.row(k).transpose() * sum;
  }
  y *= T(0.5);

  ExternalForces<T> out;
  out.body = rotationFromQuat<T>(state.orientation).transpose() *
             y.template segment<3>(3);
  for (int leg = 0; leg < kLegs; ++leg) {
    if (legIsSingular<T>(dynamics, leg)) {
      out.foot[leg].setZero();
    } else {
      out.foot[leg] = legRowsForce<T>(dynamics, y, leg);
    }
    out.body -= out.foot[leg];
  }
  for (int j = 0; j < 12; ++j) out.joint_acceleration[j] = a[j][0];
  return out;
}

// contactConsistentForces() over time, filtered.
template <class T>
struct ExternalForceState {
  static constexpr int kWindow = 150;  // ticks, 0.3 s
  Vec18<T> v_dot = Vec18<T>::Zero();
  Vec12<T> foot = Vec12<T>::Zero();
  Vec3<T> body = Vec3<T>::Zero();
  Vec12<T> joint_acceleration = Vec12<T>::Zero();
  Eigen::Matrix<T, 3, kWindow> window = Eigen::Matrix<T, 3, kWindow>::Zero();
  int next = 0;  // column of `window`
};

// One control tick. tau_d is that of updateForceObserver() at the same tick.
// Writes the force of the ground on each foot (12) and the force on the body (3,
// mean of the last kWindow ticks), both in the world frame.
template <class T>
ULA_HD void updateExternalForces(ExternalForceState<T>& s,
                                 const RobotState<T>& state,
                                 const Dynamics<T>& dynamics,
                                 const Vec18<T>& tau_d,
                                 const Vec12<T>& measured_torque,
                                 const Vec4<T>& contact_state, float* foot,
                                 float* body) {
  Vec18<T> sum = tau_d - dynamics.gravity - dynamics.coriolis;
  sum.template tail<12>() += measured_torque;
  s.v_dot = T(0.6) * s.v_dot +
            T(0.4) * dynamics.mass_inverse.lazyProduct(sum);  // eq. (19)
  const ExternalForces<T> now = contactConsistentForces<T>(
      state, dynamics, tau_d, measured_torque, s.v_dot, contact_state);
  for (int leg = 0; leg < kLegs; ++leg) {
    s.foot.template segment<3>(3 * leg) =
        T(0.85) * s.foot.template segment<3>(3 * leg) + T(0.15) * now.foot[leg];
  }
  s.body = T(0.85) * s.body + T(0.15) * now.body;
  s.joint_acceleration =
      T(0.85) * s.joint_acceleration + T(0.15) * now.joint_acceleration;
  s.window.col(s.next) = s.body;
  s.next = (s.next + 1) % ExternalForceState<T>::kWindow;

  for (int i = 0; i < 12; ++i) foot[i] = static_cast<float>(s.foot[i]);
  for (int i = 0; i < 3; ++i) {
    T total = 0;
    for (int k = 0; k < ExternalForceState<T>::kWindow; ++k) total += s.window(i, k);
    body[i] = static_cast<float>(total / T(ExternalForceState<T>::kWindow));
  }
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_FORCE_OBSERVER_HH
