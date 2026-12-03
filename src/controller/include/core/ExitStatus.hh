/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef EXITSTATUS_HH
#define EXITSTATUS_HH

#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace quadruped {

/** \brief Make a fatalError() exit non-zero.
 *
 * ModuleManager::fatalError() ends in poweroff(), which calls exit(0) (the
 * library is third-party and read-only), so a crashed controller reported
 * success to its supervisor and to the test harness. main() calls
 * installFailureExitStatus() first and markCleanExit() right before its final
 * `return 0`; any other exit() -- fatalError from any thread, or a shutdown
 * step that fails -- is turned into status 1 by an atexit handler.
 */
inline bool& cleanExitFlag() {
  static bool clean = false;
  return clean;
}

inline void markCleanExit() { cleanExitFlag() = true; }

inline void installFailureExitStatus() {
  std::atexit( [] {
    if ( cleanExitFlag() ) return;
    std::fflush( nullptr );
    _exit( 1 );
  } );
}

}  // namespace quadruped

#endif  // EXITSTATUS_HH
