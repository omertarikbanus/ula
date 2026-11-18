/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

/** \file test_unitree_joint_map.cc
 *
 * Unit tests for the pure quadcontrol <-> Go2 wire mapping
 * (src/hardware/unitreehw/UnitreeJointMap.hh). No DDS dependency: this pins
 * the safety-critical sign/sentinel/clamp contract that the driver applies
 * on every frame. Run via ctest.
 */

#include <cmath>
#include <cstdio>

#include "UnitreeJointMap.hh"

using quadcontrol::unitree::AxisWireCommand;
using quadcontrol::unitree::WireConfig;
using CmdT = MotorHW::cmd_t;
using StateT = MotorHW::state_t;

static int g_failures = 0;

#define CHECK( cond )                                             \
  do {                                                            \
    if ( !( cond ) ) {                                            \
      ++g_failures;                                               \
      printf( "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond );    \
    }                                                             \
  } while ( 0 )

static bool feq( double a, double b, double tol = 1e-6 ) {
  return std::fabs( a - b ) < tol;  // wire values are float; keep tol loose
}

int main() {
  namespace cu = quadcontrol::unitree;

  // 1. The motor index map is the identity (both use FR, FL, RR, RL x
  //    [abad, hip, knee]).
  for ( int a = 0; a < cu::kNumAxes; ++a ) CHECK( cu::kMotorIndex[a] == a );

  // 2. Default signs: abad +1, thigh -1, knee -1, for all four legs.
  for ( int leg = 0; leg < 4; ++leg ) {
    CHECK( cu::kDefaultAxisSigns[3 * leg + 0] == 1.0 );
    CHECK( cu::kDefaultAxisSigns[3 * leg + 1] == -1.0 );
    CHECK( cu::kDefaultAxisSigns[3 * leg + 2] == -1.0 );
  }

  // 3. Default-pose parity: applying the signs to quadcontrol's RL defaults
  //    reproduces unitree_rl_gym's Go2 defaults exactly. This is the written
  //    evidence that the sign table is right.
  const double qc_defaults[12] = {-0.1, -0.8, 1.5, 0.1, -0.8, 1.5,
                                  -0.1, -1.0, 1.5, 0.1, -1.0, 1.5};
  const double unitree_defaults[12] = {-0.1, 0.8,  -1.5, 0.1, 0.8,  -1.5,
                                       -0.1, 1.0,  -1.5, 0.1, 1.0,  -1.5};
  for ( int a = 0; a < 12; ++a )
    CHECK( feq( cu::kDefaultAxisSigns[a] * qc_defaults[a],
                unitree_defaults[a], 1e-12 ) );

  // 4. Wire limits: ordered, calf negative, rear thigh wider than front.
  for ( int a = 0; a < 12; ++a ) CHECK( cu::kWireQLo[a] < cu::kWireQHi[a] );
  for ( int leg = 0; leg < 4; ++leg ) {
    CHECK( cu::kWireQLo[3 * leg + 2] < 0.0 );  // calf
    CHECK( cu::kWireQHi[3 * leg + 2] < 0.0 );
  }
  CHECK( cu::kWireQLo[7] > cu::kWireQLo[1] );  // rear thigh range sits higher
  CHECK( cu::kWireQHi[7] > cu::kWireQHi[1] );

  // 5. Encode: a normal PD command maps with sign on q/dq/tau, gains
  //    unchanged, and no clamping inside the limits.
  {
    WireConfig cfg;
    CmdT cmd;
    cmd.pos = 0.1;   // controller convention
    cmd.vel = 0.2;
    cmd.tau = 1.5;
    cmd.kp = 20.0;
    cmd.kd = 0.5;
    AxisWireCommand wire;
    CHECK( cu::encodeAxisWire( 4, cmd, true, 0.0, 0.0, 2.0, cfg, wire ) );
    CHECK( feq( wire.q, -0.1 ) );    // sign(-1) * 0.1, axis 4 = FL_thigh
    CHECK( feq( wire.dq, -0.2 ) );
    CHECK( feq( wire.kp, 20.0 ) );
    CHECK( feq( wire.kd, 0.5 ) );
    CHECK( feq( wire.tau, -1.5 ) );
    CHECK( wire.mode == 0x01 );
  }

  // 6. Sentinel contract: disabled loops carry the Unitree sentinels.
  {
    WireConfig cfg;
    CmdT cmd;
    cmd.pos = 0.1;
    cmd.vel = 0.2;
    cmd.kp = 0.0;  // position loop off
    cmd.kd = 0.5;
    AxisWireCommand wire;
    CHECK( cu::encodeAxisWire( 0, cmd, true, 0.0, 0.0, 2.0, cfg, wire ) );
    CHECK( feq( wire.q, cu::kPosStopF ) );  // kp == 0 -> sentinel
    CHECK( feq( wire.dq, cmd.vel ) );       // kd > 0 -> real target

    cmd.kp = 20.0;
    cmd.kd = 0.0;  // velocity loop off
    CHECK( cu::encodeAxisWire( 0, cmd, true, 0.0, 0.0, 2.0, cfg, wire ) );
    CHECK( feq( wire.dq, cu::kVelStopF ) );  // kd == 0 -> sentinel
    CHECK( feq( wire.q, cmd.pos ) );

    // Pure torque (MdlStandUp / PASSIVE path): both loops off.
    cmd.kp = 0.0;
    cmd.kd = 0.0;
    cmd.tau = 3.0;
    CHECK( cu::encodeAxisWire( 0, cmd, true, 0.0, 0.0, 2.0, cfg, wire ) );
    CHECK( feq( wire.q, cu::kPosStopF ) );
    CHECK( feq( wire.dq, cu::kVelStopF ) );
    CHECK( feq( wire.tau, 3.0 ) );
  }

  // 7. Disabled axes are damped, never free-swinging.
  {
    WireConfig cfg;
    CmdT cmd;  // anything
    cmd.pos = 1.0;
    cmd.kp = 100.0;
    AxisWireCommand wire;
    CHECK( cu::encodeAxisWire( 3, cmd, false, 0.0, 0.0, 2.0, cfg, wire ) );
    CHECK( feq( wire.q, cu::kPosStopF ) );
    CHECK( feq( wire.kp, 0.0 ) );
    CHECK( feq( wire.kd, 2.0 ) );
    CHECK( feq( wire.tau, 0.0 ) );
  }

  // 8. Non-finite commands are rejected (the driver damps those axes).
  {
    WireConfig cfg;
    CmdT cmd;
    cmd.pos = NAN;
    cmd.kp = 20.0;
    AxisWireCommand wire;
    CHECK( !cu::encodeAxisWire( 0, cmd, true, 0.0, 0.0, 2.0, cfg, wire ) );
  }

  // 9. Wire-side total-torque clamp: a huge position error must produce a
  //    firmware-side total of exactly the limit, achieved by adjusting tau.
  {
    WireConfig cfg;
    CmdT cmd;
    cmd.pos = 10.0;  // far outside limits -> clamped to the wire limit
    cmd.vel = 0.0;
    cmd.tau = 0.0;
    cmd.kp = 100.0;
    cmd.kd = 0.0;
    AxisWireCommand wire;
    CHECK( cu::encodeAxisWire( 0, cmd, true, 0.0, 0.0, 2.0, cfg, wire ) );
    // Reconstruct the firmware-side total from the wire values and the
    // measured state (q_meas = 0 -> wire 0 for the identity-sign abad).
    const double total =
        wire.kp * ( wire.q - 0.0 ) + wire.kd * ( wire.dq - 0.0 ) + wire.tau;
    CHECK( feq( total, 23.7, 1e-3 ) );  // abad limit
    // And the wire target itself was clamped into the position limits.
    CHECK( wire.q <= cu::kWireQHi[0] - cfg.limit_margin + 1e-6 );
    CHECK( wire.q >= cu::kWireQLo[0] + cfg.limit_margin - 1e-6 );
  }

  // 10. Decode round trip: q_ctrl -> wire -> decode == q_ctrl (offsets too).
  {
    WireConfig cfg;
    cfg.offsets[2] = 0.05;  // knee offset
    const double q_ctrl = 1.23;
    const double q_wire = cfg.signs[2] * q_ctrl + cfg.offsets[2];
    StateT st;
    cu::decodeAxisWire( 2, q_wire, -0.4, 2.0, cfg, st );
    CHECK( feq( st.pos, q_ctrl ) );
    CHECK( feq( st.vel, 0.4 ) );  // sign(-1) * (-0.4)
    CHECK( feq( st.tau, -2.0 ) );
  }

  if ( g_failures == 0 ) {
    printf( "test_unitree_joint_map: all checks passed\n" );
    return 0;
  }
  printf( "test_unitree_joint_map: %d FAILURE(S)\n", g_failures );
  return 1;
}
