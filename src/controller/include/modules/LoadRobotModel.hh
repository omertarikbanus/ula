/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_LOADROBOTMODEL_HH
#define QUADRUPED_LOADROBOTMODEL_HH

#include <exception>
#include <memory>
#include <string>

#include "dynamics/ParseURDFtoQuadruped.h"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

// Builds the robot model from [simulation] urdf_path and sphere_foot. A failed
// parse leaves an empty model that must not be controlled with, so it raises a
// fatal error in the name of `module` and returns null.
template <typename T>
std::unique_ptr<Quadruped<T>> loadRobotModel(rtcore::ModuleManager* mgr,
                                             const char* module) {
  std::string urdf_path = "/app/src/controller/models/go2/go2.urdf";
  bool sphere_foot = false;
  rtcore::ConfigTable config;
  if (mgr && mgr->getConfigTable("simulation", config)) {
    const std::string config_path = config.getString("urdf_path");
    if (!config_path.empty()) urdf_path = config_path;
    sphere_foot = config.getBool("sphere_foot", false);
  }

  bool ok = false;
  std::unique_ptr<Quadruped<T>> model;
  try {
    model = std::make_unique<Quadruped<T>>(ParseURDFtoQuadruped<T>(
        urdf_path, RobotType::MINI_CHEETAH, &ok, sphere_foot));
  } catch (const std::exception& e) {
    // The parser's number reads throw on unparsable values.
    mgr->fatalError(module, "URDF parse threw for '%s': %s", urdf_path.c_str(),
                    e.what());
    return nullptr;
  }
  if (!ok) {
    mgr->fatalError(module,
                    "URDF parse failed for '%s' -- refusing to run with an "
                    "empty robot model",
                    urdf_path.c_str());
    return nullptr;
  }
  return model;
}

}  // namespace quadruped

#endif  // QUADRUPED_LOADROBOTMODEL_HH
