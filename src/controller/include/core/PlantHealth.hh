/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef QUADCONTROL_CORE_PLANTHEALTH_HH
#define QUADCONTROL_CORE_PLANTHEALTH_HH

#include <cstdint>

namespace quadruped {

/**
 * Read-only plant-health view used by the operator path.  It is deliberately
 * separate from EstopLatch: the Supervisor may inspect the driver's existing
 * watchdogs but can never clear or weaken them.  A backend that does not
 * implement this interface (for example the MuJoCo-only simulation binary)
 * reads as unhealthy, so an enabled operator profile stays PASSIVE.
 */
class PlantHealthProvider {
 public:
  virtual ~PlantHealthProvider() = default;

  /** \brief Lowstate was received within the backend's freshness timeout. */
  virtual bool stateFresh() const = 0;

  /** \brief Latched emergency-stop bits (0 means clear). */
  virtual std::uint32_t estopFlags() const = 0;
};

}  // namespace quadruped

#endif  // QUADCONTROL_CORE_PLANTHEALTH_HH
