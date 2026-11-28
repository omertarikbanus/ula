/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef GO2CLOCKHW_HH
#define GO2CLOCKHW_HH

#include <chrono>

#include "rtcore/ClockHW.hh"
#include "rtcore/NanoTimer.hh"

/** \brief Wall-clock pacing for the Go2 hardware process.
 *
 * Same absolute-deadline NanoTimer scheme as RobotClockHW, but readClock()
 * uses a monotonic steady clock (RobotClockHW's system_clock is jumpable by
 * NTP, which must never shift the controller's timebase).
 */
class Go2ClockHW : public rtcore::ClockHW {
 public:
  Go2ClockHW();
  ~Go2ClockHW() override;

  rtcore::CLOCK readClock() override;
  void waitPeriod() override;
  void setPeriod( rtcore::CLOCK period ) override;

 private:
  rtcore::NanoTimer* _timer = nullptr;
  std::chrono::time_point<std::chrono::steady_clock> _start;
};

#endif  // GO2CLOCKHW_HH
