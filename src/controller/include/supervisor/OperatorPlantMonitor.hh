/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef OPERATOR_PLANT_MONITOR_HH
#define OPERATOR_PLANT_MONITOR_HH

#include <cmath>
#include <cstdint>

#include "supervisor/OperatorModeArbiter.hh"

namespace quadruped {

/** \brief Sensed plant inputs for the operator arbiter.
 *
 * These are measurements, not timers: the driver's lowstate freshness and
 * estop latch, plus the state estimator's pose/velocity.  A missing driver
 * (for example the pure MuJoCo simulation binary) reads as unhealthy, which
 * latches the operator path in PASSIVE.
 */
struct OperatorPlantInput {
  bool state_valid = false;  // finite estimator state
  // Measured stand-up pose reached: the joint controllers track their
  // commanded trajectory within tolerance.  This is the completion signal,
  // not an elapsed-time proxy and not the estimated base height: the height
  // estimator is not observable while the robot is still lying down, so a
  // height threshold could never be met (it deadlocks the handoff).
  bool standup_pose_reached = false;
  // Diagnostics for the completion gate, logged by the Supervisor.
  double standup_joint_error = 0.0;  // m vertical foot tracking error
  bool standup_final_pose = false;    // final stand pose is the commanded one
  double height = 0.0;       // m, estimated base height
  double roll = 0.0;         // rad, IMU
  double pitch = 0.0;        // rad, IMU
  double v_body = 0.0;       // m/s, norm
  double omega_body = 0.0;   // rad/s, norm
  bool driver_fresh = false; // lowstate received within the driver timeout
  std::uint32_t estop_flags = 0;  // driver EstopLatch bits (0 = clear)
};

struct OperatorPlantMonitorConfig {
  // Sensed stand-up completion: the joint controllers must track the
  // stand-up trajectory within a tolerance, and the IMU must stay level, for
  // a dwell.  The timer only debounces the measured condition.
  double standup_max_tilt = 0.5;
  double standup_dwell_s = 0.30;
  // Estimated base height that separates "lying down" from "stood up" for
  // the completion signal. The collapsed pose reads ~0.06 m; a stood-up
  // Go2 reads >= 0.2 m.
  double standup_min_height = 0.17;
  // Metres of foot-position tracking error still counted as "reached".
  double standup_pose_tolerance = 0.02;
  // Sensed balance readiness for a gait handoff.
  double balance_max_speed = 0.20;
  double balance_max_omega = 0.60;
};

/** \brief Converts sensed plant state into the arbiter's PlantObservation.
 *
 * The monitor advances its own sequence/time on every call (the Supervisor
 * loop is the liveness source; the driver freshness is the plant health
 * source).  A frozen stream cannot self-heal: an unchanged call time makes
 * the arbiter see a frozen plant, and a driver that stops publishing makes
 * `healthy` false.
 */
class OperatorPlantMonitor {
 public:
  explicit OperatorPlantMonitor(
      const OperatorPlantMonitorConfig& config = OperatorPlantMonitorConfig())
      : config_(config) {}

  PlantObservation update(double now, const OperatorPlantInput& in,
                          bool in_standup, bool in_balance) {
    const bool healthy = in.state_valid && in.driver_fresh &&
                         in.estop_flags == 0;

    const bool level = in.state_valid &&
                       std::isfinite(in.roll) && std::isfinite(in.pitch) &&
                       std::fabs(in.roll) <= config_.standup_max_tilt &&
                       std::fabs(in.pitch) <= config_.standup_max_tilt;

    const bool risen = in.state_valid && std::isfinite(in.height) &&
                       in.height >= config_.standup_min_height;
    const bool standup_candidate =
        in_standup && healthy && level && risen && in.standup_pose_reached;
    if (!standup_candidate) {
      _standup_since = -1.0;
      _standup_complete = false;
    } else if (_standup_since < 0.0) {
      _standup_since = now;
      _standup_complete = false;
    } else if (!_standup_complete &&
               (now - _standup_since) >= config_.standup_dwell_s) {
      _standup_complete = true;
    }

    PlantObservation out;
    out.sequence = ++_sequence;
    out.time = now;
    out.healthy = healthy;
    out.standup_complete = in_standup && healthy && _standup_complete;
    out.balance_settled =
        in_balance && healthy && level &&
        std::isfinite(in.v_body) && std::isfinite(in.omega_body) &&
        std::fabs(in.v_body) <= config_.balance_max_speed &&
        std::fabs(in.omega_body) <= config_.balance_max_omega;
    return out;
  }

  bool standupComplete() const { return _standup_complete; }

 private:
  OperatorPlantMonitorConfig config_;
  std::uint64_t _sequence = 0;
  double _standup_since = -1.0;
  bool _standup_complete = false;
};

}  // namespace quadruped

#endif  // OPERATOR_PLANT_MONITOR_HH
