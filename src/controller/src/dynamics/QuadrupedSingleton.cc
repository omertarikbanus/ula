/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#include "dynamics/QuadrupedSingleton.hh"

#include <mutex>

namespace quadruped {

std::unique_ptr<Quadruped<float>> QuadrupedSingleton::_instance;

void QuadrupedSingleton::initializeFromURDF(const std::string& urdf_path,
                                            RobotType robot_type) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  if (_instance) return;
  _instance = std::make_unique<Quadruped<float>>(
      ParseURDFtoQuadruped<float>(urdf_path, robot_type));
}

Quadruped<float>& QuadrupedSingleton::get() {
  if (!_instance) {
    _instance = std::make_unique<Quadruped<float>>(
        ParseURDFtoQuadruped<float>("../models/demir_1/demir_1.urdf",
                                    RobotType::MINI_CHEETAH));
  }
  return *_instance;
}

bool QuadrupedSingleton::isInitialized() {
  return _instance != nullptr;
}

}  // namespace quadruped
