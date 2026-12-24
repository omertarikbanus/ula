/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "Go2ClockHW.hh"

using namespace rtcore;

Go2ClockHW::Go2ClockHW() {
  _timer = new NanoTimer();
  _timer->start( 1000 * _period );  // _period is us, NanoTimer wants ns

  _start = std::chrono::steady_clock::now();
}

Go2ClockHW::~Go2ClockHW() {
  if ( _timer ) {
    _timer->stop();
    delete _timer;
    _timer = nullptr;
  }
}

CLOCK Go2ClockHW::readClock() {
  const auto now = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::microseconds>( now - _start )
      .count();
}

void Go2ClockHW::waitPeriod() {
  if ( _timer ) _timer->wait_period();
}

void Go2ClockHW::setPeriod( CLOCK period ) {
  ClockHW::setPeriod( period );

  if ( _timer ) {
    // Restart the timer safely (RobotClockHW leaks the previous deadline).
    _timer->stop();
    _timer->start( 1000 * _period );
  }
}
