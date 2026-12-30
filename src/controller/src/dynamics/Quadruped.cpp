/*! @file Quadruped.cpp
 *  @brief Data structure containing parameters for quadruped robot
 *
 *  This file contains the Quadruped class.  This stores all the parameters for
 * a quadruped robot.  There are utility functions to generate Quadruped objects
 * for Cheetah 3 (and eventually mini-cheetah). robotModel() and legGeometry()
 * give the numbers the control functions in control/core need.
 */

#include "dynamics/Quadruped.h"

#include <stdexcept>

#include "math/orientation_tools.h"

using namespace ori;

/*!
 * Flip signs of elements of a vector V depending on which leg it belongs to
 */
template <typename T, typename T2>
Vec3<T> withLegSigns(const Eigen::MatrixBase<T2>& v, int legID) {
  static_assert(T2::ColsAtCompileTime == 1 && T2::RowsAtCompileTime == 3,
                "Must have 3x1 matrix");
  switch (legID) {
    case 0:
      return Vec3<T>(v[0], -v[1], v[2]);
    case 1:
      return Vec3<T>(v[0], v[1], v[2]);
    case 2:
      return Vec3<T>(-v[0], -v[1], v[2]);
    case 3:
      return Vec3<T>(-v[0], v[1], v[2]);
    default:
      throw std::runtime_error("Invalid leg id!");
  }
}

/*!
 * The numbers the rigid-body dynamics needs
 */
template <typename T>
ula::core::RobotModel<T> Quadruped<T>::robotModel() {
  ula::core::RobotModel<T> model;
  model.base_inertia = _bodyInertia.getMatrix();
  SpatialInertia<T>* links[3] = {&_abadInertia, &_hipInertia, &_kneeInertia};
  SpatialInertia<T>* rotors[3] = {&_abadRotorInertia, &_hipRotorInertia,
                                  &_kneeRotorInertia};
  for (int leg = 0; leg < 4; ++leg) {
    for (int joint = 0; joint < 3; ++joint) {
      SpatialInertia<T> link = *links[joint], rotor = *rotors[joint];
      if (getSideSign(leg) < 0) {
        link = link.flipAlongAxis(CoordinateAxis::Y);
        rotor = rotor.flipAlongAxis(CoordinateAxis::Y);
      }
      model.link_inertia[leg][joint] = link.getMatrix();
      model.rotor_inertia[leg][joint] = rotor.getMatrix();
    }
    model.joint_position[leg][0] = withLegSigns<T>(_abadLocation, leg);
    model.joint_position[leg][1] = withLegSigns<T>(_hipLocation, leg);
    model.joint_position[leg][2] = withLegSigns<T>(_kneeLocation, leg);
    model.rotor_position[leg][0] = withLegSigns<T>(_abadRotorLocation, leg);
    model.rotor_position[leg][1] = withLegSigns<T>(_hipRotorLocation, leg);
    model.rotor_position[leg][2] = _kneeRotorLocation;
  }
  model.joint_rotation[0] = Mat3<T>::Identity();
  model.joint_rotation[1] = coordinateRotation<T>(CoordinateAxis::Z, T(M_PI));
  model.joint_rotation[2] = Mat3<T>::Identity();
  model.gear_ratio[0] = _abadGearRatio;
  model.gear_ratio[1] = _hipGearRatio;
  model.gear_ratio[2] = _kneeGearRatio;
  model.foot_point = Vec3<T>(0, 0, -_kneeLinkLength);
  model.foot_radius = _sphereFoot ? _footRadius : T(0);
  model.gravity = Vec3<T>(0, 0, -9.81);
  return model;
}

/*!
 * The numbers the leg kinematics needs
 */
template <typename T>
ula::core::LegGeometry<T> Quadruped<T>::legGeometry() {
  ula::core::LegGeometry<T> geometry;
  for (int leg = 0; leg < 4; ++leg) geometry.hip[leg] = getHipLocation(leg);
  geometry.abad = _abadLinkLength;
  geometry.thigh = _hipLinkLength;
  geometry.calf = _kneeLinkLength;
  geometry.knee_y = _kneeLinkY_offset;
  geometry.abad_x = _abadXOffset;
  geometry.foot_radius = _footRadius;
  geometry.knee_lower_limit = _kneeLowerLimit;
  geometry.sphere_foot = _sphereFoot;
  return geometry;
}

template class Quadruped<double>;
template class Quadruped<float>;
