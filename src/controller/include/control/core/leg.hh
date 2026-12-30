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

}  // namespace ula::core

#endif  // ULA_CONTROL_CORE_LEG_HH
