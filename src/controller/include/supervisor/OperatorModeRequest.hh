/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef OPERATOR_MODE_REQUEST_HH
#define OPERATOR_MODE_REQUEST_HH

#include <cstdint>

#include "supervisor/OperatorModeArbiter.hh"

namespace quadruped {

/** \brief Whether the Supervisor may apply `requested` next.
 *
 * This is the single legal-transition gate between the operator arbiter and
 * the Supervisor state machine.  The arbiter already moves one step at a
 * time; this is defence in depth so a corrupted/merged request can never
 * skip PASSIVE -> LOCOMOTION or switch gaits directly, and so a fault can
 * always fall back to PASSIVE.
 *
 * `allow_rl` is false for the current MPC+WBIC slice: the residual policy
 * wiring is a separate slice, so an RL request is rejected rather than
 * entering a state whose modules are not wired.
 */
inline bool operatorStepAllowed(OperatorMode current, OperatorMode requested,
                                bool allow_rl = false) {
  if (requested == current) return true;
  // A stand-down/fault is always allowed: PASSIVE is the damped state.
  if (requested == OperatorMode::Passive) return true;

  switch (current) {
    case OperatorMode::Passive:
      return requested == OperatorMode::StandUp;
    case OperatorMode::StandUp:
      return requested == OperatorMode::BalanceStand;
    case OperatorMode::BalanceStand:
      if (requested == OperatorMode::Locomotion) return true;
      return allow_rl && requested == OperatorMode::RlLocomotion;
    case OperatorMode::Locomotion:
      // No direct gait switch and no mode skip; PASSIVE handled above.
      return false;
    case OperatorMode::RlLocomotion:
      return false;
  }
  return false;
}

/** \brief Name for diagnostics and logs (never used for control). */
inline const char* operatorModeName(OperatorMode mode) {
  switch (mode) {
    case OperatorMode::Passive:
      return "PASSIVE";
    case OperatorMode::StandUp:
      return "STAND_UP";
    case OperatorMode::BalanceStand:
      return "BALANCE_STAND";
    case OperatorMode::Locomotion:
      return "LOCOMOTION";
    case OperatorMode::RlLocomotion:
      return "RL_LOCOMOTION";
  }
  return "INVALID";
}

inline const char* operatorLatchName(OperatorLatch latch) {
  switch (latch) {
    case OperatorLatch::None:
      return "none";
    case OperatorLatch::Startup:
      return "startup";
    case OperatorLatch::PlantFault:
      return "plant_fault";
    case OperatorLatch::PlantExpired:
      return "plant_expired";
    case OperatorLatch::InputExpired:
      return "input_expired";
    case OperatorLatch::InputSession:
      return "input_session";
    case OperatorLatch::InputReplay:
      return "input_replay";
    case OperatorLatch::Deadman:
      return "deadman";
    case OperatorLatch::Stop:
      return "stop";
  }
  return "invalid";
}

}  // namespace quadruped

#endif  // OPERATOR_MODE_REQUEST_HH
