/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef UNITREEJOINTMAP_HH
#define UNITREEJOINTMAP_HH

#include <array>
#include <cmath>
#include <cstdint>

#include "hardware/MotorHW.hh"

namespace quadcontrol {
namespace unitree {

/** \brief Pure mapping between quadcontrol's joint convention and the Go2
 * wire (unitree_sdk2 LowCmd/LowState) convention. No DDS dependency, so it
 * is unit-testable without the SDK (src/tests/test_unitree_joint_map.cc).
 *
 * Controller axis = leg * 3 + joint; legs FR, FL, RR, RL; joints
 * [abad, hip, knee]. The Unitree Go2 motor index has the identical layout
 * (FR 0-2, FL 3-5, RR 6-8, RL 9-11), so the index map is the identity.
 *
 * Signs are NOT the identity: quadcontrol's Unitree-ROS-derived model
 * flexes thigh and knee opposite to the Go2 SDK convention. Evidence:
 * config/robots/sim/envpool_train_rudin.toml documents that its MJCF's
 * thigh/knee axes are (0,-1,0) against the URDF's (0,1,0), i.e.
 * q_quadcontrol = [q_hip, -q_thigh, -q_calf]. Applying these signs to the
 * quadcontrol RL defaults [-0.1,-0.8,+1.5, ...] reproduces unitree_rl_gym's
 * Go2 defaults [-0.1,+0.8,-1.5, ...] exactly. The mapping is
 * safety-critical and is re-verified empirically (testing pipeline Stage 2 /
 * hardware gate H2) before any power-on.
 */
constexpr int kNumAxes = 12;

// Controller axis -> Unitree motor index (identity).
constexpr std::array<int, kNumAxes> kMotorIndex = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

// Controller -> wire sign for position, velocity and torque. PD gains are
// sign-invariant (see plan docs/GO2_HARDWARE_MODE_PLAN.md §5.2-5.3).
constexpr std::array<double, kNumAxes> kDefaultAxisSigns = {
    1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0};

// Joint position limits on the wire (Unitree convention, Go2 URDF): hip
// +-1.0472; thigh front [-1.5708, 3.4907], rear [-0.5236, 4.5379] (the rear
// thigh range differs from the front); calf [-2.7227, -0.83776].
constexpr std::array<double, kNumAxes> kWireQLo = {
    -1.0472, -1.5708, -2.7227, -1.0472, -1.5708, -2.7227,
    -1.0472, -0.5236, -2.7227, -1.0472, -0.5236, -2.7227};
constexpr std::array<double, kNumAxes> kWireQHi = {
    1.0472, 3.4907, -0.83776, 1.0472, 3.4907, -0.83776,
    1.0472, 4.5379, -0.83776, 1.0472, 4.5379, -0.83776};

// Unitree servo sentinels: with a control loop disabled, its target field
// must carry the sentinel, never a stale number (go2_low_level.cpp:18-19).
constexpr double kPosStopF = 2.146e9;
constexpr double kVelStopF = 16000.0;

/** \brief Wire-side configuration (configurable signs/offsets, tested
 * defaults). Offsets are added on the wire: q_wire = sign * q_ctrl + offset.
 */
struct WireConfig {
  std::array<double, kNumAxes> signs = kDefaultAxisSigns;
  std::array<double, kNumAxes> offsets = {};  // rad; Go2 encoders are absolute
  double limit_margin = 0.05;                 // rad, shrinks kWireQ{Lo,Hi}
  std::array<double, 3> max_torque = {23.7, 23.7, 45.43};  // Nm, [abad,hip,knee]
};

/** \brief Per-axis encoded wire command. */
struct AxisWireCommand {
  float q = 0.0f;    // rad (wire)
  float dq = 0.0f;   // rad/s (wire)
  float kp = 0.0f;   // Nm/rad
  float kd = 0.0f;   // Nm/(rad/s)
  float tau = 0.0f;  // Nm feed-forward (wire)
  uint8_t mode = 0;  // 0x01 = servo (PMSM); 0x00 = off
  // Wire-side clamps that altered this command: bit0 = position-limit clamp,
  // bit1 = total-torque clamp. Diagnostic only.
  uint8_t clamped = 0;
};

/** \brief Encodes one axis command into wire values.
 *
 * Applies the sign/offset map, Unitree sentinels for disabled loops, the
 * wire-side position-limit clamp and a total-torque clamp evaluated with the
 * freshest measurement (the controller's own clamp uses one-tick-old state,
 * so this bounds what the firmware will actually apply).
 *
 * \param cmd Controller command (quadcontrol convention).
 * \param enabled Axis enable state; disabled axes are damped (kp=0,
 *        kd=kd_damp), never left in free swing.
 * \param q_meas_ctrl, qd_meas_ctrl Latest measured joint state in controller
 *        convention (used only for the total-torque clamp).
 * \param kd_damp Damping gain used for disabled/damped axes.
 * \param out Encoded wire command.
 * \return false if the command contains non-finite values (the caller should
 *         damp that axis; the sim applies the same NaN policy).
 */
inline bool encodeAxisWire( unsigned int axis, const MotorHW::cmd_t& cmd,
                            bool enabled, double q_meas_ctrl,
                            double qd_meas_ctrl, double kd_damp,
                            const WireConfig& cfg, AxisWireCommand& out ) {
  if ( axis >= kNumAxes ) return false;

  const double sign = cfg.signs[axis];
  const double offset = cfg.offsets[axis];
  out.mode = 0x01;
  out.clamped = 0;

  if ( !enabled ) {
    // Safe default for any axis the controller has not taken ownership of.
    out.q = static_cast<float>( kPosStopF );
    out.dq = 0.0f;
    out.kp = 0.0f;
    out.kd = static_cast<float>( kd_damp );
    out.tau = 0.0f;
    return true;
  }

  if ( !std::isfinite( cmd.pos ) || !std::isfinite( cmd.vel ) ||
       !std::isfinite( cmd.tau ) || !std::isfinite( cmd.kp ) ||
       !std::isfinite( cmd.kd ) ) {
    return false;
  }

  const double kp = cmd.kp > 0.0 ? cmd.kp : 0.0;
  const double kd = cmd.kd > 0.0 ? cmd.kd : 0.0;

  double q_wire = sign * cmd.pos + offset;
  const double dq_wire = sign * cmd.vel;
  double tau_ff = sign * cmd.tau;

  if ( kp > 0.0 ) {
    // Clamp the wire-side target into (limits +- margin).
    const double lo = kWireQLo[axis] + cfg.limit_margin;
    const double hi = kWireQHi[axis] - cfg.limit_margin;
    if ( q_wire < lo ) {
      q_wire = lo;
      out.clamped |= 0x01;
    }
    if ( q_wire > hi ) {
      q_wire = hi;
      out.clamped |= 0x01;
    }
  }

  // Wire-side total-torque clamp with the freshest measurement:
  //   total = kp*(q_des - q) + kd*(dq_des - dq) + tau_ff, clamp, re-derive.
  if ( std::isfinite( q_meas_ctrl ) && std::isfinite( qd_meas_ctrl ) ) {
    const double q_meas_wire = sign * q_meas_ctrl + offset;
    const double qd_meas_wire = sign * qd_meas_ctrl;
    double total = kp * ( q_wire - q_meas_wire ) +
                   kd * ( dq_wire - qd_meas_wire ) + tau_ff;
    const double limit = cfg.max_torque[axis % 3];
    if ( total > limit ) {
      total = limit;
      out.clamped |= 0x02;
    }
    if ( total < -limit ) {
      total = -limit;
      out.clamped |= 0x02;
    }
    tau_ff = total - kp * ( q_wire - q_meas_wire ) -
             kd * ( dq_wire - qd_meas_wire );
  }

  // Unitree sentinel contract: a disabled loop carries its sentinel.
  out.q = ( kp > 0.0 ) ? static_cast<float>( q_wire )
                       : static_cast<float>( kPosStopF );
  out.dq = ( kd > 0.0 ) ? static_cast<float>( dq_wire )
                        : static_cast<float>( kVelStopF );
  out.kp = static_cast<float>( kp );
  out.kd = static_cast<float>( kd );
  out.tau = static_cast<float>( tau_ff );
  return true;
}

/** \brief Damping wire command for one axis (kp=0, kd=kd_damp, tau=0). */
inline AxisWireCommand dampingWireCommand( double kd_damp ) {
  AxisWireCommand cmd;
  cmd.q = static_cast<float>( kPosStopF );
  cmd.dq = 0.0f;
  cmd.kp = 0.0f;
  cmd.kd = static_cast<float>( kd_damp );
  cmd.tau = 0.0f;
  cmd.mode = 0x01;
  return cmd;
}

/** \brief Decodes one axis of wire state into the controller convention.
 *
 * q_ctrl = sign * (q_wire - offset); velocities and torques use the same
 * sign (offsets apply to position only). The timestamp is left untouched so
 * the caller stamps it on its own monotonic clock.
 */
inline void decodeAxisWire( unsigned int axis, double q_wire, double dq_wire,
                            double tau_wire, const WireConfig& cfg,
                            MotorHW::state_t& out ) {
  if ( axis >= kNumAxes ) return;
  const double sign = cfg.signs[axis];
  out.pos = sign * ( q_wire - cfg.offsets[axis] );
  out.vel = sign * dq_wire;
  out.tau = sign * tau_wire;
}

}  // namespace unitree
}  // namespace quadcontrol

#endif  // UNITREEJOINTMAP_HH
