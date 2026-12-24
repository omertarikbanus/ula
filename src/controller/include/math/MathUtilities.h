/*! @file MathUtilities.h
 *  @brief Utility functions for math
 *
 */

#ifndef PROJECT_MATHUTILITIES_H
#define PROJECT_MATHUTILITIES_H

#include <Eigen/Dense>

/*!
 * Square a number
 */
template <typename T>
T square(T a) {
  return a * a;
}

#endif  // PROJECT_MATHUTILITIES_H
