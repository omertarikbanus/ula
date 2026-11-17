/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_QUADRUPED_SINGLETON_HH
#define QUADRUPED_QUADRUPED_SINGLETON_HH

#include <memory>
#include <string>

#include "dynamics/ParseURDFtoQuadruped.h"

namespace quadruped {

class QuadrupedSingleton {
 public:
  static void initializeFromURDF(const std::string& urdf_path,
                                 RobotType robot_type);
  static Quadruped<float>& get();
  static bool isInitialized();

 private:
  static std::unique_ptr<Quadruped<float>> _instance;
};

}  // namespace quadruped

#endif  // QUADRUPED_QUADRUPED_SINGLETON_HH
