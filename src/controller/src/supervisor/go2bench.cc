/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

/** \file go2bench.cc
 *
 * Scripted low-level exercises of the Go2 hardware backend for the testing
 * pipeline (docs/GO2_TESTING_PIPELINE.md, Stages 2-3) and the hardware
 * bring-up gates H1-H3. Runs the hardware layer plus one command-generator
 * module: no supervisor, no control stack.
 *
 * Modes:
 *   listen       H1: servo off, print joint states (hand-move and verify
 *                signs/order with zero torque output)
 *   damping      all axes damped for the given duration
 *   probe-signs  Stage 2/H2: per-axis position steps; verifies the joint
 *                sign map end-to-end (command +0.2 rad in controller
 *                convention, the joint must move that way)
 *   probe-sat    Stage 2/H2: per-axis pure-torque saturation; verifies the
 *                wire-side torque limits (23.7 / 45.43 Nm)
 *   stand        Stage 3/H3: ramp from the measured pose to the default
 *                pose and hold (position PD)
 *
 * Usage: go2bench <mode> [duration_s]
 * The final line "BENCH RESULT ..." is machine-readable for the harness.
 */

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <array>
#include <cmath>
#include <string>

#include "MdlUnitreeDriver.hh"
#include "UnitreeJointMap.hh"

#include "core/ControllerPeriod.hh"
#include "core/ExitStatus.hh"
#include "core/ModuleDefs.hh"
#include "hardware/MotorHW.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/Hardware.hh"
#include "rtcore/Module.hh"
#include "rtcore/ModuleManager.hh"

using namespace rtcore;

namespace {

constexpr int kNumAxes = 12;

const char* kAxisNames[kNumAxes] = {
    "FR_abad", "FR_thigh", "FR_knee", "FL_abad", "FL_thigh", "FL_knee",
    "RR_abad", "RR_thigh", "RR_knee", "RL_abad", "RL_thigh", "RL_knee"};

enum class BenchMode { kListen, kDamping, kProbeSigns, kProbeSat, kStand };

struct BenchConfig {
  double stiffness = 60.0;  // official stand-example gains
  double damping = 5.0;
  double ramp_s = 2.0;
  double kd_damp = 2.0;
  std::array<double, kNumAxes> default_q = {
      -0.1, -0.8, 1.5, 0.1, -0.8, 1.5, -0.1, -1.0, 1.5, 0.1, -1.0, 1.5};
};

BenchConfig readBenchConfig( ModuleManager* mgr ) {
  BenchConfig cfg;
  ConfigTable bench;
  if ( mgr->getConfigTable( "go2_bench", bench ) ) {
    cfg.stiffness = bench.getDouble( "stiffness", cfg.stiffness );
    cfg.damping = bench.getDouble( "damping", cfg.damping );
    cfg.ramp_s = bench.getDouble( "ramp_s", cfg.ramp_s );
    cfg.kd_damp = bench.getDouble( "kd_damp", cfg.kd_damp );
  }
  // Default pose and deployment gains come from [rl_joint_pd] (single source
  // with RL parity; the bench gains above are for the stand exercise only).
  ConfigTable rl;
  if ( mgr->getConfigTable( "rl_joint_pd", rl ) ) {
    ConfigArray q( &rl, "default_joint_positions" );
    if ( q.isValid() ) {
      for ( int a = 0; a < kNumAxes; ++a )
        cfg.default_q[a] = q.getDoubleAt( a, cfg.default_q[a] );
    }
  }
  return cfg;
}

class MdlBench : public Module {
 public:
  MdlBench( BenchMode mode, double duration_s )
      : Module( "MdlBench", 0, SINGLE_USER ),
        _mode( mode ),
        _duration_s( duration_s ) {}

  void init() override {
    _motorhw = MotorHW::instance();
    if ( _motorhw == nullptr )
      _mgr->fatalError( "MdlBench", "No MotorHW instance" );
    _cfg = readBenchConfig( _mgr );

    // Watchdog visibility in all modes (fault-injection stage).
    _driver = dynamic_cast<MdlUnitreeDriver*>(
        _mgr->findModule( "MdlUnitreeDriver", 0 ) );

    if ( _mode == BenchMode::kListen ) {
      // Servo off: frames carry mode 0x00 so nothing resists hand-moving.
      if ( _driver ) _driver->setServoEnabled( false );
      for ( int a = 0; a < kNumAxes; ++a ) _motorhw->grab( a );
      return;
    }

    for ( int a = 0; a < kNumAxes; ++a ) {
      _motorhw->grab( a );
      _motorhw->enable( a );
      MotorHW::state_t st;
      _motorhw->getState( a, st );
      _q0[a] = st.pos;
      _cmd[a] = MotorHW::cmd_t{};
    }
    _t0 = CLOCK_TO_SEC( _mgr->readClock() );
  }

  void uninit() override {
    if ( _motorhw == nullptr ) return;
    for ( int a = 0; a < kNumAxes; ++a ) {
      MotorHW::cmd_t damp{};
      damp.kd = _cfg.kd_damp;  // damping, never free swing
      _motorhw->setCommand( a, damp );
      _motorhw->disable( a );
      _motorhw->release( a );
    }
    if ( _driver ) _driver->setServoEnabled( true );
  }

  void activate() override {}
  void deactivate() override {}
  void update() override;

 private:
  void writeCommands_();
  void reportDamping_( double t );
  void reportListen_();
  bool stepProbeSigns_( double t );
  bool stepProbeSat_( double t );
  bool stepStand_( double t );

  BenchMode _mode;
  double _duration_s;
  BenchConfig _cfg;
  MotorHW* _motorhw = nullptr;
  MdlUnitreeDriver* _driver = nullptr;

  std::array<MotorHW::cmd_t, kNumAxes> _cmd{};
  std::array<double, kNumAxes> _q0{};
  std::array<double, kNumAxes> _probe_dq{};
  std::array<double, kNumAxes> _probe_step{};
  std::array<double, kNumAxes> _probe_tau{};
  double _t0 = 0.0;
  double _last_print = 0.0;
  bool _done = false;
  bool _steps_ready = false;

  // Probe sequencing: 0.5 s settle, then 0.6 s per axis, 0.5 s tail.
  static constexpr double kSettleS = 0.5;
  static constexpr double kAxisWindowS = 0.6;
  static constexpr double kTailS = 0.5;
};

constexpr double MdlBench::kSettleS;
constexpr double MdlBench::kAxisWindowS;
constexpr double MdlBench::kTailS;

void MdlBench::writeCommands_() {
  if ( _mode == BenchMode::kListen ) return;
  for ( int a = 0; a < kNumAxes; ++a ) _motorhw->setCommand( a, _cmd[a] );
}

void MdlBench::update() {
  const double t = CLOCK_TO_SEC( _mgr->readClock() ) - _t0;

  switch ( _mode ) {
    case BenchMode::kListen:
      reportListen_();
      if ( t >= _duration_s ) _done = true;
      break;
    case BenchMode::kDamping:
      for ( int a = 0; a < kNumAxes; ++a ) {
        _cmd[a] = MotorHW::cmd_t{};
        _cmd[a].kd = _cfg.kd_damp;
      }
      reportDamping_( t );
      if ( t >= _duration_s ) _done = true;
      break;
    case BenchMode::kProbeSigns:
      _done = stepProbeSigns_( t );
      break;
    case BenchMode::kProbeSat:
      _done = stepProbeSat_( t );
      break;
    case BenchMode::kStand:
      _done = stepStand_( t );
      break;
  }

  writeCommands_();
  if ( _done || ( _duration_s > 0.0 && t >= _duration_s ) ) {
    _mgr->exitMainLoop();
  }
}

void MdlBench::reportDamping_( double t ) {
  if ( t - _last_print < 1.0 ) return;
  _last_print = t;
  MotorHW::state_t st;
  double max_qd = 0.0;
  for ( int a = 0; a < kNumAxes; ++a ) {
    _motorhw->getState( a, st );
    max_qd = std::fmax( max_qd, std::fabs( st.vel ) );
  }
  // Watchdog visibility for the fault-injection stage: the driver flags
  // stale-state/remote/overrun estops that force damping below the module
  // stack.
  char estop[64] = "n/a";
  if ( _driver ) {
    snprintf( estop, sizeof( estop ), "0x%x age=%lldms",
              _driver->estopFlags(),
              (long long)( _driver->stateAgeUs() / 1000 ) );
  }
  printf( "[bench damping] t=%5.1fs max|qd|=%6.3f rad/s estop=%s\n", t,
          max_qd, estop );
}

void MdlBench::reportListen_() {
  const double t = CLOCK_TO_SEC( _mgr->readClock() ) - _t0;
  if ( t - _last_print < 0.25 ) return;
  _last_print = t;
  printf( "[bench listen] t=%6.2fs q:", t );
  MotorHW::state_t st;
  for ( int a = 0; a < kNumAxes; ++a ) {
    _motorhw->getState( a, st );
    printf( " %7.3f", st.pos );
  }
  printf( "\n" );
}

bool MdlBench::stepProbeSigns_( double t ) {
  // Position-step probe: command q0 + step (controller convention) with
  // stiff PD; the joint must move in the step direction. The step direction
  // follows available headroom (a slumped robot can have joints pinned at a
  // wire limit, where a fixed +0.2 would only hit the clamp). Gravity-robust
  // (unlike a pure-torque probe) and exercises the full
  // encode -> physics -> decode round trip.
  namespace cu = quadcontrol::unitree;
  if ( !_steps_ready ) {
    // Controller-space limits from the wire limits and the configured signs
    // (offsets are zero by default and tiny in practice).
    rtcore::ConfigTable ucfg;
    std::array<double, kNumAxes> signs = cu::kDefaultAxisSigns;
    if ( _mgr->getConfigTable( "unitree_sdk2", ucfg ) ) {
      rtcore::ConfigArray sarr( &ucfg, "joint_signs" );
      if ( sarr.isValid() )
        for ( int a = 0; a < kNumAxes; ++a )
          signs[a] = sarr.getDoubleAt( a, cu::kDefaultAxisSigns[a] );
    }
    for ( int a = 0; a < kNumAxes; ++a ) {
      // For sign=-1 axes the wire high limit maps to the controller-space
      // low limit; order the bounds before measuring headroom.
      const double c1 = signs[a] * cu::kWireQHi[a];
      const double c2 = signs[a] * cu::kWireQLo[a];
      const double hi_ctrl = std::fmax( c1, c2 );
      const double lo_ctrl = std::fmin( c1, c2 );
      if ( hi_ctrl - _q0[a] > 0.35 )
        _probe_step[a] = 0.2;
      else if ( _q0[a] - lo_ctrl > 0.35 )
        _probe_step[a] = -0.2;
      else
        _probe_step[a] = 0.0;  // boxed in at both limits; nothing to probe
    }
    _steps_ready = true;
  }

  const int axis = static_cast<int>( ( t - kSettleS ) / kAxisWindowS );
  for ( int a = 0; a < kNumAxes; ++a ) {
    _cmd[a] = MotorHW::cmd_t{};
    _cmd[a].kd = _cfg.kd_damp;
  }
  if ( axis < 0 ) return false;  // settle phase
  if ( axis < kNumAxes ) {
    _cmd[axis].pos = _q0[axis] + _probe_step[axis];
    _cmd[axis].kp = 100.0;
    _cmd[axis].kd = 5.0;
    MotorHW::state_t st;
    _motorhw->getState( axis, st );
    _probe_dq[axis] = st.pos - _q0[axis];
    return false;
  }
  if ( t < kSettleS + kNumAxes * kAxisWindowS + kTailS ) return false;

  // Report: every probed axis must have moved clearly in its step direction.
  printf( "\n%-9s %10s %8s %10s %10s  %s\n", "axis", "q0", "step",
          "delta_q", "expect", "result" );
  int bad = 0;
  int probed = 0;
  for ( int a = 0; a < kNumAxes; ++a ) {
    if ( _probe_step[a] == 0.0 ) {
      printf( "%-9s %10.3f %8s %10.3f %10s  %s\n", kAxisNames[a], _q0[a],
              "-", _probe_dq[a], "-", "SKIP" );
      continue;
    }
    ++probed;
    // Signed displacement must clearly follow the commanded step direction.
    const bool ok = ( _probe_step[a] > 0.0 ) ? ( _probe_dq[a] > 0.08 )
                                             : ( _probe_dq[a] < -0.08 );
    if ( !ok ) ++bad;
    char expect[16];
    snprintf( expect, sizeof( expect ), "%s %.3f",
              _probe_step[a] > 0 ? ">" : "<",
              _probe_step[a] > 0 ? 0.08 : -0.08 );
    printf( "%-9s %10.3f %8.1f %10.3f %10s  %s\n", kAxisNames[a], _q0[a],
            _probe_step[a], _probe_dq[a], expect, ok ? "PASS" : "FAIL" );
  }
  printf( "BENCH RESULT mode=probe_signs pass=%d bad_axes=%d probed=%d\n",
          bad == 0 && probed >= 8, bad, probed );
  return true;
}

bool MdlBench::stepProbeSat_( double t ) {
  // Pure-torque saturation probe: |tau_est| must reach the per-joint limit
  // (the wire-side ctrlrange clamp: 23.7 / 23.7 / 45.43 Nm).
  const int axis = static_cast<int>( ( t - kSettleS ) / kAxisWindowS );
  for ( int a = 0; a < kNumAxes; ++a ) {
    _cmd[a] = MotorHW::cmd_t{};
    _cmd[a].kd = _cfg.kd_damp;
  }
  if ( axis < 0 ) return false;
  if ( axis < kNumAxes ) {
    _cmd[axis].tau = 100.0;  // kp=kd=0: pure torque, sentinel-encoded
    MotorHW::state_t st;
    _motorhw->getState( axis, st );
    _probe_tau[axis] = std::fabs( st.tau );
    return false;
  }
  if ( t < kSettleS + kNumAxes * kAxisWindowS + kTailS ) return false;

  static const double kLimits[3] = {23.7, 23.7, 45.43};
  printf( "\n%-9s %10s %10s  %s\n", "axis", "|tau_est|", "limit", "result" );
  int bad = 0;
  for ( int a = 0; a < kNumAxes; ++a ) {
    const double limit = kLimits[a % 3];
    const bool ok = _probe_tau[a] > 0.9 * limit;
    if ( !ok ) ++bad;
    printf( "%-9s %10.3f %10.2f  %s\n", kAxisNames[a], _probe_tau[a], limit,
            ok ? "PASS" : "FAIL" );
  }
  printf( "BENCH RESULT mode=probe_sat pass=%d bad_axes=%d\n", bad == 0,
          bad );
  return true;
}

bool MdlBench::stepStand_( double t ) {
  // Ramp from the measured pose to the default pose (smoothstep), then
  // hold. Gains ramp in over the same interval to avoid the startup jerk.
  const double s = _cfg.ramp_s > 0.0
                       ? std::fmin( 1.0, t / _cfg.ramp_s )
                       : 1.0;
  const double ease = s * s * ( 3.0 - 2.0 * s );
  for ( int a = 0; a < kNumAxes; ++a ) {
    _cmd[a].pos = _q0[a] + ease * ( _cfg.default_q[a] - _q0[a] );
    _cmd[a].vel = 0.0;
    _cmd[a].kp = _cfg.stiffness * ease;
    _cmd[a].kd = _cfg.damping;
    _cmd[a].tau = 0.0;
  }
  if ( t - _last_print >= 1.0 && t > _cfg.ramp_s ) {
    _last_print = t;
    double max_err = 0.0;
    MotorHW::state_t st;
    for ( int a = 0; a < kNumAxes; ++a ) {
      _motorhw->getState( a, st );
      max_err = std::fmax( max_err,
                           std::fabs( st.pos - _cfg.default_q[a] ) );
    }
    printf( "[bench stand] t=%5.1fs max|q-q_des|=%6.3f rad\n", t, max_err );
  }
  if ( t < _duration_s ) return false;

  double max_err = 0.0;
  int worst = 0;
  MotorHW::state_t st;
  for ( int a = 0; a < kNumAxes; ++a ) {
    _motorhw->getState( a, st );
    const double err = std::fabs( st.pos - _cfg.default_q[a] );
    if ( err > max_err ) {
      max_err = err;
      worst = a;
    }
  }
  printf( "\nstand: max error %0.3f rad at %s (target %.3f)\n", max_err,
          kAxisNames[worst], _cfg.default_q[worst] );
  const bool pass = max_err < 0.2;
  printf( "BENCH RESULT mode=stand pass=%d max_err=%.3f\n", pass, max_err );
  return true;
}

void print_usage( const char* program ) {
  printf( "Usage: %s <mode> [duration_s]\n", program );
  printf( "Modes: listen | damping | probe-signs | probe-sat | stand\n" );
  printf(
      "  listen       servo off, print joint states (gate H1)\n"
      "  damping      all axes damped (default 5 s)\n"
      "  probe-signs  per-axis position steps, verifies the sign map "
      "(Stage 2)\n"
      "  probe-sat    per-axis torque saturation (Stage 2)\n"
      "  stand        ramp to default pose and hold (Stage 3, default 10 s)\n" );
}

}  // namespace

static ModuleManager* _mgr = nullptr;

void exit_on_ctrl_c( int ) {
  static bool invoked = false;
  if ( invoked ) return;
  invoked = true;
  if ( !_mgr ) { quadruped::markCleanExit(); exit( 0 ); }
  _mgr->message( "User Ctrl-C: Shutting down!" );
  _mgr->exitMainLoop();
}

int main( int argc, char** argv ) {
  if ( argc < 2 ) {
    print_usage( argv[0] );
    return 1;
  }

  BenchMode mode;
  double duration = -1.0;  // <0: mode default
  const std::string mode_str = argv[1];
  if ( mode_str == "listen" ) {
    mode = BenchMode::kListen;
    duration = 10.0;
  } else if ( mode_str == "damping" ) {
    mode = BenchMode::kDamping;
    duration = 5.0;
  } else if ( mode_str == "probe-signs" ) {
    mode = BenchMode::kProbeSigns;
    duration = 30.0;
  } else if ( mode_str == "probe-sat" ) {
    mode = BenchMode::kProbeSat;
    duration = 30.0;
  } else if ( mode_str == "stand" ) {
    mode = BenchMode::kStand;
    duration = 10.0;
  } else {
    print_usage( argv[0] );
    return 1;
  }
  if ( argc > 2 ) duration = atof( argv[2] );

  quadruped::installFailureExitStatus();

  ModuleManager mm;
  _mgr = &mm;
  signal( SIGINT, exit_on_ctrl_c );
  signal( SIGTERM, exit_on_ctrl_c );

  mm.clearConfig();
  bool res = mm.appendConfigFile( "list.toml" );
  res = res && mm.appendConfigFile( "versionlist.toml" );
  res = res && mm.appendConfigFile( "robotlist.toml" );
  if ( !res )
    mm.fatalError( "main", "Could not find one or more configuration files!" );
  if ( !mm.finalizeConfig() )
    mm.fatalError( "main", "Error reading configuration files!" );

  initHardware( &mm );
  quadruped::applyControllerPeriod( &mm );

  // CREATE_MODULE requires a default constructor; MdlBench takes arguments,
  // so mirror the macro's config lookup explicitly.
  MdlBench* bench = new MdlBench( mode, duration );
  {
    const auto it = moduleConfig.find( ModuleId_t{"MdlBench", bench->getIndex()} );
    if ( it == moduleConfig.end() )
      mm.fatalError( "main", "Could not find config for %s", bench->getName() );
    mm.addModule( bench, it->second.period, it->second.offset, it->second.order );
  }
  mm.activateModule( bench );

  mm.message( "\n** Entering main loop..." );
  mm.mainLoop();
  mm.message( "\n** Main loop exited..." );

  mm.deactivateModule( bench );
  // DESTROY_MODULE is not parenthesized for '&object' arguments.
  mm.removeModule( bench );
  delete bench;

  cleanupHardware();
  mm.shutdown();
  quadruped::markCleanExit();
  return 0;
}
