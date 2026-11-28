/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#include <unistd.h>

#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <sys/mman.h>
#endif

#include <cmath>

#include "Go2ClockHW.hh"
#include "Go2IMUHW.hh"
#include "Go2MotorHW.hh"
#include "MdlUnitreeDriver.hh"

#include "core/ModuleDefs.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/Module.hh"
#include "rtcore/ModuleManager.hh"

using namespace rtcore;

HARDWARE_IMPL( MotorHW );
HARDWARE_IMPL( IMUHW );
HARDWARE_IMPL( ClockHW );

static ModuleManager* _mgr = nullptr;
static Go2ClockHW* _clockhw = nullptr;
static Go2MotorHW* _motorhw = nullptr;
static Go2IMUHW* _imuhw = nullptr;
static MdlUnitreeDriver* _driver = nullptr;

// Real-time setup, [threads] main_cpuset / main_priority (RobotHW.cc
// pattern). Failures are warnings: SCHED_FIFO needs rtprio/CAP_SYS_NICE.
static void configureRealTime_() {
  pthread_t thread = pthread_self();
  ConfigTable tc( _mgr->getConfigRoot(), "threads" );
  ConfigArray cpus( &tc, "main_cpuset" );
  if ( cpus.isValid() ) {
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO( &cpuset );
    for ( int i = 0; i < cpus.size(); i++ ) {
      if ( cpus.hasTypeAt( i, ConfigType::Int ) )
        CPU_SET( cpus.getIntAt( i, 0 ), &cpuset );
    }
    if ( pthread_setaffinity_np( thread, sizeof( cpu_set_t ), &cpuset ) )
      _mgr->warning( "initHardware(GO2)",
                     "Could not set main thread cpu affinity." );
#else
    _mgr->message( "CPU affinity not supported on this platform" );
#endif
  }
  if ( tc.hasType( "main_priority", ConfigType::Int ) ) {
#ifdef __linux__
    struct sched_param param;
    param.sched_priority = (unsigned int)tc.getInt( "main_priority", 98.0 );
    if ( sched_setscheduler( ::getpid(), SCHED_FIFO, &param ) )
      _mgr->warning( "initHardware(GO2)",
                     "Could not set main thread scheduler "
                     "(needs rtprio/CAP_SYS_NICE)." );
#else
    _mgr->message( "Real-time scheduling not available on this platform" );
#endif
  }
}

void initHardware( ModuleManager* mm ) {
  _mgr = mm;
  _mgr->message( "initHardware(GO2): Initializing hardware components..." );

  configureRealTime_();

  // Optionally lock memory: page faults inside the 500 Hz loop are the main
  // source of jitter beyond scheduling.
  {
    ConfigTable cfg( _mgr->getConfigRoot(), "unitree_sdk2" );
    if ( cfg.isValid() && cfg.getBool( "lock_memory", false ) ) {
#ifdef __linux__
      if ( mlockall( MCL_CURRENT | MCL_FUTURE ) )
        _mgr->warning( "initHardware(GO2)", "mlockall failed" );
#endif
    }
  }

  // The Go2 low-level stream runs at 500 Hz. The control period is fixed in
  // config (a property of the controller) and is only validated here, never
  // negotiated.
  {
    ConfigTable control( _mgr->getConfigRoot(), "control_parameters" );
    const double controller_dt =
        control.isValid() ? control.getDouble( "controller_dt", 0.0 ) : 0.0;
    if ( std::fabs( controller_dt - 0.002 ) > 1e-9 )
      _mgr->fatalError( "initHardware(GO2)",
                        "controller_dt must be 0.002 s (500 Hz) for the Go2 "
                        "low-level stream, got %g",
                        controller_dt );
  }

  // 1. Driver module first: the hardware wrappers receive a pointer to it
  // and module init()s resolve the singletons below once, later.
  CREATE_MODULE( _mgr, MdlUnitreeDriver, _driver );
  ACTIVATE_MODULE( _mgr, _driver );

  // 2. Create and register the hardware class instances.
  _clockhw = new Go2ClockHW;
  ClockHW::registerInstance( _clockhw );
  mm->setClockHW( _clockhw );

  _motorhw = new Go2MotorHW( _driver );
  MotorHW::registerInstance( _motorhw );

  _imuhw = new Go2IMUHW( _driver );
  IMUHW::registerInstance( _imuhw );
}

void cleanupHardware() {
  if ( !_mgr ) return;
  _mgr->message( "cleanupHardware(GO2): Shutting down hardware components..." );

  if ( _driver ) {
    // The stream is the keep-alive: end it on damping, never on a stale
    // command (~0.3 s at 500 Hz).
    _driver->publishDampingFrames( 150 );
    DEACTIVATE_MODULE( _mgr, _driver );
    // The driver is intentionally leaked (not DESTROY_MODULE'd): its DDS
    // callback may still fire, and CycloneDDS-CXX 0.10.2 cannot safely
    // destroy a live listener channel (see MdlUnitreeDriver::uninit). The
    // module is deactivated, so update() no longer runs; process exit
    // reclaims everything.
  }

  // ChannelFactory::Release() is deliberately not called: it destroys the
  // participant with live listener channels attached (same race).

  delete _imuhw;
  _imuhw = nullptr;
  delete _motorhw;
  _motorhw = nullptr;
  delete _clockhw;
  _clockhw = nullptr;
  _mgr = nullptr;
}
