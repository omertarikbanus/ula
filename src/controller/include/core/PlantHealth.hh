/*
 * Copyright (C) 2026 Ömer Tarık Banuş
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
