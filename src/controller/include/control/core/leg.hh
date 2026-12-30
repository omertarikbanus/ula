/*
 * Leg geometry, leg commands and joint commands. From LegController.h/.cpp of
 * MIT Cheetah-Software. All quantities are in the "leg frame", which has the
 * orientation of the body frame and its origin at the ab/ad pivot.
 */

#ifndef ULA_CONTROL_CORE_LEG_HH
#define ULA_CONTROL_CORE_LEG_HH

#include "control/core/common.hh"

/*!
 * Data sent from the control algorithm to the legs.
 */
template <typename T>
struct LegControllerCommand {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  ULA_HD LegControllerCommand() { zero(); }

  ULA_HD void zero() {
    tauFeedForward.setZero();
    forceFeedForward.setZero();
    qDes.setZero();
    qdDes.setZero();
    pDes.setZero();
    vDes.setZero();
    kpCartesian.setZero();
    kdCartesian.setZero();
    kpJoint.setZero();
    kdJoint.setZero();
  }

  Vec3<T> tauFeedForward, forceFeedForward, qDes, qdDes, pDes, vDes;
  Mat3<T> kpCartesian, kdCartesian, kpJoint, kdJoint;
};

namespace ula::core {

template <class T>
struct LegGeometry {
  Vec3<T> hip[4];  // ab/ad pivots in the body frame
  T abad, thigh, calf, knee_y, abad_x, foot_radius, knee_lower_limit;
  bool sphere_foot;
};

// Foot position p and Jacobian J of `leg` in the leg frame, at joint angles q
// (ab/ad, hip, knee). With sphere_foot they are those of the sphere's material
// point at its lowest point, along `down` (world -z in body coordinates);
// otherwise `down` is unused.
template <class T>
ULA_HD void legKinematics(const LegGeometry<T>& geometry, int leg,
                          const Vec3<T>& q, const Vec3<T>& down, Vec3<T>& p,
                          Mat3<T>& J) {
  const T l1 = geometry.abad, l2 = geometry.thigh, l3 = geometry.calf;
  const T l4 = geometry.knee_y, l5 = geometry.abad_x;
  const T side = (leg % 2 == 0) ? T(-1) : T(1);  // right legs are -1
  const T front = (leg < 2) ? T(1) : T(-1);

  const T s1 = std::sin(q[0]), s2 = std::sin(q[1]), s3 = std::sin(q[2]);
  const T c1 = std::cos(q[0]), c2 = std::cos(q[1]), c3 = std::cos(q[2]);
  const T c23 = c2 * c3 - s2 * s3;
  const T s23 = s2 * c3 + c2 * s3;

  J(0, 0) = 0;
  J(0, 1) = l3 * c23 + l2 * c2;
  J(0, 2) = l3 * c23;
  J(1, 0) = l3 * c1 * c23 + l2 * c1 * c2 - (l1 + l4) * side * s1;
  J(1, 1) = -l3 * s1 * s23 - l2 * s1 * s2;
  J(1, 2) = -l3 * s1 * s23;
  J(2, 0) = l3 * s1 * c23 + l2 * c2 * s1 + (l1 + l4) * side * c1;
  J(2, 1) = l3 * c1 * s23 + l2 * c1 * s2;
  J(2, 2) = l3 * c1 * s23;

  p[0] = l3 * s23 + l2 * s2 + l5 * front;
  p[1] = (l1 + l4) * side * c1 + l3 * (s1 * c23) + l2 * c2 * s1;
  p[2] = (l1 + l4) * side * s1 - l3 * (c1 * c23) - l2 * c1 * c2;

  if (!geometry.sphere_foot) return;
  // Sphere centre to contact point; v_contact = v_centre + w_calf x o.
  const Vec3<T> o = geometry.foot_radius * down;
  Mat3<T> Jw;  // calf angular velocity per joint rate
  Jw(0, 0) = 1;
  Jw(0, 1) = 0;
  Jw(0, 2) = 0;
  Jw(1, 0) = 0;
  Jw(1, 1) = -c1;
  Jw(1, 2) = -c1;
  Jw(2, 0) = 0;
  Jw(2, 1) = -s1;
  Jw(2, 2) = -s1;
  J -= crossMatrix<T>(o) * Jw;
  p += o;
}

// One leg's command to the motors, and the torque it is expected to give.
template <class T>
struct JointCommand {
  Vec3<T> q_des, qd_des, tau_ff, kp, kd, tau_total;
};

template <class Derived>
ULA_HD bool anyNan(const Eigen::MatrixBase<Derived>& m) {
  for (int i = 0; i < m.size(); ++i) {
    if (std::isnan(m.derived().coeff(i))) return true;
  }
  return false;
}

// Adds the Cartesian and joint feedback of `command` to its feed-forward
// torque and clamps the total to torque_limit (where the limit is positive).
// tau_ff is what the motor must add to its own joint PD to give that total.
// Only the diagonals of the joint gains go to the motor. A NaN in q or in the
// command gives an all-zero result.
template <class T>
ULA_HD JointCommand<T> jointCommand(const LegControllerCommand<T>& command,
                                    const Vec3<T>& q, const Vec3<T>& qd,
                                    const Vec3<T>& p, const Vec3<T>& v,
                                    const Mat3<T>& J,
                                    const Vec3<T>& torque_limit) {
  JointCommand<T> out;
  if (anyNan(q) || anyNan(command.tauFeedForward) ||
      anyNan(command.forceFeedForward) || anyNan(command.qDes) ||
      anyNan(command.qdDes) || anyNan(command.pDes) || anyNan(command.vDes) ||
      anyNan(command.kpCartesian) || anyNan(command.kdCartesian) ||
      anyNan(command.kpJoint) || anyNan(command.kdJoint)) {
    out.q_des.setZero();
    out.qd_des.setZero();
    out.tau_ff.setZero();
    out.kp.setZero();
    out.kd.setZero();
    out.tau_total.setZero();
    return out;
  }

  Vec3<T> legTorque = command.tauFeedForward;
  Vec3<T> footForce = command.forceFeedForward;
  footForce += command.kpCartesian * (command.pDes - p);
  footForce += command.kdCartesian * (command.vDes - v);
  legTorque += J.transpose() * footForce;
  const Vec3<T> total = legTorque + command.kpJoint * (command.qDes - q) +
                        command.kdJoint * (command.qdDes - qd);

  for (int joint = 0; joint < 3; ++joint) {
    const T kp = command.kpJoint(joint, joint);
    const T kd = command.kdJoint(joint, joint);
    const T limit = torque_limit[joint];
    T tau = total[joint];
    if (limit > 0) tau = clampTo(tau, -limit, limit);
    out.q_des[joint] = command.qDes[joint];
    out.qd_des[joint] = command.qdDes[joint];
    out.kp[joint] = kp;
    out.kd[joint] = kd;
    out.tau_total[joint] = tau;
    out.tau_ff[joint] =
        tau - kp * (command.qDes[joint] - q[joint]) -
        kd * (command.qdDes[joint] - qd[joint]);
  }
  return out;
}

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_LEG_HH
