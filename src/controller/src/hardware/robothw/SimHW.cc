/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

// main.cc is shared between the `robot` and `simulation` executables and
// unconditionally calls simHWGetDriver()/simHWGetStepPeriod()/
// simHWSetPeriod() to adopt the model's step period. Those are MuJoCo-only
// concepts implemented by mujocohw; on real hardware there is no sim driver,
// so simHWGetDriver() returns nullptr here and main.cc's `if (sim_driver)`
// guard skips the rest, leaving rtcore's step period untouched.

#include "hardware/SimHW.hh"

MdlSimDriver* simHWGetDriver(rtcore::ModuleManager*) { return nullptr; }
rtcore::CLOCK simHWGetStepPeriod(MdlSimDriver*) { return 0; }
void simHWSetPeriod(MdlSimDriver*, rtcore::CLOCK) {}
