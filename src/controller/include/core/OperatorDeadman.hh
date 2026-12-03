/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef OPERATORDEADMAN_HH
#define OPERATORDEADMAN_HH

namespace quadruped {

/** \brief Interface through which the safety layer reads the operator's
 * deadman (hold-to-run) state without linking the operator input module.
 *
 * Implemented by MdlOperatorInput and located via findModule + dynamic_cast,
 * like RemoteStateProvider.
 */
class OperatorDeadmanProvider {
 public:
  virtual ~OperatorDeadmanProvider() = default;

  /** \brief True when the operator input path is configured and enabled; the
   * safety layer then takes the deadman from here instead of the Unitree
   * remote. */
  virtual bool operatorDeadmanActive() const = 0;

  /** \brief True only while the operator link is fresh and the deadman is
   * held. Stale, replayed or missing data reads as released. */
  virtual bool operatorDeadmanHeld() const = 0;
};

}  // namespace quadruped

#endif  // OPERATORDEADMAN_HH
