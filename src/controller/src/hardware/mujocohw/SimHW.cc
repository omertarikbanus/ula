/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 *
 * Changes: Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "hardware/SimHW.hh"

#include <memory>
#include <mutex>
#include <unordered_map>

#include "rtcore/ModuleManager.hh"
#include "SimMotorHW.hh"
#include "SimIMUHW.hh"
#include "SimClockHW.hh"
#include "MdlSimDriver.hh"
#include "core/ModuleDefs.hh"

using namespace rtcore;

HARDWARE_IMPL(MotorHW);
HARDWARE_IMPL(IMUHW);
HARDWARE_IMPL(ClockHW);

namespace {
struct SimHWContext {
  ModuleManager* mgr{nullptr};
  MdlSimDriver* simdriver{nullptr};
  ClockHW* clockhw{nullptr};
  MotorHW* motorhw{nullptr};
  IMUHW* imuhw{nullptr};
};

std::mutex g_simhw_mutex;
std::unordered_map<ModuleManager*, std::unique_ptr<SimHWContext>> g_simhw_ctxs;

SimHWContext* getContextLocked(ModuleManager* mm) {
  auto it = g_simhw_ctxs.find(mm);
  if (it == g_simhw_ctxs.end()) {
    return nullptr;
  }
  return it->second.get();
}
}  // namespace

MdlSimDriver* simHWGetDriver(ModuleManager* mm) {
  std::lock_guard<std::mutex> lock(g_simhw_mutex);
  SimHWContext* ctx = getContextLocked(mm);
  return ctx ? ctx->simdriver : nullptr;
}

MotorHW* simHWGetMotorHW(ModuleManager* mm) {
  std::lock_guard<std::mutex> lock(g_simhw_mutex);
  SimHWContext* ctx = getContextLocked(mm);
  return ctx ? ctx->motorhw : nullptr;
}

IMUHW* simHWGetIMUHW(ModuleManager* mm) {
  std::lock_guard<std::mutex> lock(g_simhw_mutex);
  SimHWContext* ctx = getContextLocked(mm);
  return ctx ? ctx->imuhw : nullptr;
}

ClockHW* simHWGetClockHW(ModuleManager* mm) {
  std::lock_guard<std::mutex> lock(g_simhw_mutex);
  SimHWContext* ctx = getContextLocked(mm);
  return ctx ? ctx->clockhw : nullptr;
}

SimForceState simHWGetForceState(MdlSimDriver* driver) {
  return driver ? driver->forceState() : SimForceState{};
}

std::array<float, 4> simHWGetFootContactState(MdlSimDriver* driver,
                                              float min_normal_force) {
  return driver ? driver->footContactState(min_normal_force)
                : std::array<float, 4>{};
}

std::array<float, 12> simHWGetFootContactForces(MdlSimDriver* driver) {
  return driver ? driver->footContactForces() : std::array<float, 12>{};
}

int simHWGetPenalizedCollisionCount(MdlSimDriver* driver) {
  return driver ? driver->penalizedCollisionCount() : 0;
}

rtcore::CLOCK simHWGetStepPeriod(MdlSimDriver* driver) {
  return driver ? driver->simStepPeriod() : 0;
}

SimRobotState simHWGetRobotState(MdlSimDriver* driver) {
  return driver ? driver->robotState() : SimRobotState{};
}

void simHWSetRobotState(MdlSimDriver* driver, const SimRobotState& state) {
  if (driver) driver->setRobotState(state);
}

void simHWAddBaseLinearVelocityXY(MdlSimDriver* driver, double vx, double vy) {
  if (driver) driver->addBaseLinearVelocityXY(vx, vy);
}

void simHWSetFriction(MdlSimDriver* driver, double mu) {
  if (driver) driver->setFriction(mu);
}

double simHWGetGroundFriction(MdlSimDriver* driver) {
  return driver ? driver->groundFriction() : 0.0;
}

void simHWSetTerrainHeight(MdlSimDriver* driver, double height) {
  if (driver) driver->setTerrainHeight(height);
}

void simHWSetCourse(MdlSimDriver* driver,
                    const std::array<double, kNumCourseKinds>& difficulty) {
  if (driver) driver->setCourse(difficulty);
}

std::vector<SimCourseObstacle> simHWGetCourse(MdlSimDriver* driver) {
  return driver ? driver->course() : std::vector<SimCourseObstacle>{};
}

std::vector<double> simHWGetGroundHeights(
    MdlSimDriver* driver, const std::vector<std::array<double, 2>>& xy) {
  return driver ? driver->groundHeights(xy) : std::vector<double>(xy.size(), 0.0);
}

double simHWGetBaseContactForceNorm(MdlSimDriver* driver) {
  return driver ? driver->baseContactForceNorm() : 0.0;
}

void simHWResetSimulation(MdlSimDriver* driver) {
  if (!driver) return;
  driver->resetSimulation();
}

void simHWInvalidateModuleCache(MdlSimDriver* driver) {
  if (!driver) return;
  driver->invalidateModuleCache();
}

void initHardware(ModuleManager* mm) {
  initHardware(mm, true, true, 0);
}

void initHardware(ModuleManager* mm, bool register_default, bool enable_render,
                  int env_id, unsigned int run_seed) {
  if (!mm) return;

  std::lock_guard<std::mutex> lock(g_simhw_mutex);
  if (getContextLocked(mm)) {
    return;
  }

  auto ctx = std::make_unique<SimHWContext>();
  ctx->mgr = mm;

  mm->message("initHardware(SIM): Initializing hardware components...");

  // No need for idle time for the simulation. Setting this to nonzero values
  // results in an additional call to waitPeriod for ClockHW
  mm->setMinIdleTime(0.0);

  // 1. Create, add and activate modules necessary for what needs to
  // be done below the hardware layer.
  // Must precede construction: CREATE_MODULE -> addModule() -> init() ->
  // _createSimulation() seeds the force RNG, so the driver has to know its
  // env id before it exists. See MdlSimDriver::setPendingEnvId().
  MdlSimDriver::setPendingEnvId(env_id);
  MdlSimDriver::setPendingRunSeed(run_seed);
  CREATE_MODULE(mm, MdlSimDriver, ctx->simdriver);
  if (ctx->simdriver) {
    ctx->simdriver->setAllowVideoRecord(enable_render);
  }
  ACTIVATE_MODULE(mm, ctx->simdriver);

  // 2. Create and register specific instances of all hardware classes
  auto* simclock = new SimClockHW(ctx->simdriver);
  ctx->clockhw = simclock;
  if (register_default) {
    ClockHW::registerInstance(ctx->clockhw);
  }
  if (ctx->clockhw) {
    mm->setClockHW(ctx->clockhw);
    ConfigTable simConfig;
    bool hasSimConfig = mm->getConfigTable("simulation", simConfig);
    if (hasSimConfig) {
      bool realtime = simConfig.getBool("realtime", false);
      simclock->setRealtime(realtime);
    }
  }

  ctx->motorhw = new SimMotorHW(ctx->simdriver);
  if (register_default) {
    MotorHW::registerInstance(ctx->motorhw);
  }
  ctx->imuhw = new SimIMUHW(ctx->simdriver);
  if (register_default) {
    IMUHW::registerInstance(ctx->imuhw);
  }

  // 3. Step-period fallback: adopt the model timestep only when the
  // controller period is not fixed in config. supervisor/main.cc and
  // RLPipelineRuntime call quadruped::applyControllerPeriod() after
  // initHardware(), which overrides this whenever [control_parameters]
  // controller_dt is present (the normal case).
  {
    ConfigTable control_config;
    const bool has_controller_dt =
        mm->getConfigTable("control_parameters", control_config) &&
        control_config.getDouble("controller_dt", 0.0) > 0.0;
    if (!has_controller_dt) {
      const CLOCK model_period = ctx->simdriver->simStepPeriod();
      if (model_period > 0) mm->setStepPeriod(model_period);
    }
  }

  g_simhw_ctxs.emplace(mm, std::move(ctx));
}

void cleanupHardware(ModuleManager* mm) {
  if (!mm) return;

  std::unique_ptr<SimHWContext> ctx;
  {
    std::lock_guard<std::mutex> lock(g_simhw_mutex);
    auto it = g_simhw_ctxs.find(mm);
    if (it == g_simhw_ctxs.end()) {
      return;
    }
    ctx = std::move(it->second);
    g_simhw_ctxs.erase(it);
  }

  if (!ctx || !ctx->mgr) return;

  ctx->mgr->message("cleanupHardware(SIM): Cleaning up hardware components...");

  // Deactivate, remove and delele modules.
  DEACTIVATE_MODULE(ctx->mgr, ctx->simdriver);
  DESTROY_MODULE(ctx->mgr, ctx->simdriver);

  delete ctx->clockhw;
  delete ctx->imuhw;
  delete ctx->motorhw;
}

// The rtcore entry point of the standalone programs, which have one manager.
void cleanupHardware() {
  ModuleManager* mgr = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_simhw_mutex);
    if (!g_simhw_ctxs.empty()) mgr = g_simhw_ctxs.begin()->first;
  }
  cleanupHardware(mgr);
}
