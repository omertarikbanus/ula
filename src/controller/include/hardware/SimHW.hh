/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef SIMHW_HH
#define SIMHW_HH

#include <array>
#include <vector>

#include "hardware/IMUHW.hh"
#include "hardware/MotorHW.hh"
#include "rtcore/ClockHW.hh"

namespace rtcore {
class ModuleManager;
}

class MdlSimDriver;
struct SimForceState {
  double time = 0.0;
  double onset = -1.0;
  double applied[3] = {0.0, 0.0, 0.0};
  int direction = -1;
  double requested_impulse = 0.0;
  int ramp_level = 0;      // index into external_force_ramp_ceilings
  double ramp_time = 0.0;  // simulated seconds over all episodes
};
SimForceState simHWGetForceState(MdlSimDriver* driver);
std::array<float, 4> simHWGetFootContactState(
    MdlSimDriver* driver, float min_normal_force = 0.0f);
// Floor's force on each leg (world frame, N), legs FR, FL, HR, HL: 3 * leg + axis.
std::array<float, 12> simHWGetFootContactForces(MdlSimDriver* driver);
int simHWGetPenalizedCollisionCount(MdlSimDriver* driver);

// Ground-truth rigid-body state of the simulated robot, in the controller's
// joint convention (axis = leg * 3 + joint, legs FR, FL, RR, RL). The base
// velocities are WORLD-frame, matching Isaac Gym's root-state tensor, which is
// what legged_gym reads and writes. `tau` is the torque MuJoCo actually applied
// on the last physics step, i.e. after the actuator force-range clip.
struct SimRobotState {
  double base_pos[3] = {0.0, 0.0, 0.0};
  double base_quat_wxyz[4] = {1.0, 0.0, 0.0, 0.0};
  double lin_vel_world[3] = {0.0, 0.0, 0.0};
  double ang_vel_world[3] = {0.0, 0.0, 0.0};
  double q[12] = {};
  double qd[12] = {};
  double tau[12] = {};
  double work = 0.0;  // J since the start: |torque by speed| over motors and physics steps
};
SimRobotState simHWGetRobotState(MdlSimDriver* driver);
// Overwrite pose and velocities (tau and work are ignored), then re-run forward
// kinematics and refresh the driver's sensor caches.
void simHWSetRobotState(MdlSimDriver* driver, const SimRobotState& state);
// Adds to the base's world-frame x/y velocity.
void simHWAddBaseLinearVelocityXY(MdlSimDriver* driver, double dvx, double dvy);
// Sliding friction of every geom, floor included. MuJoCo combines a contact
// pair's friction with max(), so this sets every contact's coefficient.
void simHWSetFriction(MdlSimDriver* driver, double mu);
// Sliding friction of the ground plane geom as declared by the MJCF.
double simHWGetGroundFriction(MdlSimDriver* driver);
// Bump height (m, peak to peak) of the ground drawn at every later reset;
// above zero the model needs a height field named "terrain".
void simHWSetTerrainHeight(MdlSimDriver* driver, double height);
// An obstacle course ahead of the spawn point instead (FillCourse in
// RoughTerrain.hh), drawn anew at every later reset. One difficulty per kind,
// from 0 (level ground) to 1.
enum SimCourseKind { kRough = 0, kHill, kBlocks, kStairs, kNumCourseKinds };
struct SimCourseObstacle {
  int kind = kRough;
  double x0 = 0.0, x1 = 0.0;  // where it begins and ends
};
void simHWSetCourse(MdlSimDriver* driver,
                    const std::array<double, kNumCourseKinds>& difficulty);
// The obstacles of the current ground, in order along x.
std::vector<SimCourseObstacle> simHWGetCourse(MdlSimDriver* driver);
// True height of the ground at each world (x, y).
std::vector<double> simHWGetGroundHeights(
    MdlSimDriver* driver, const std::vector<std::array<double, 2>>& xy);
// Norm of the net contact force on the floating-base body (world frame).
double simHWGetBaseContactForceNorm(MdlSimDriver* driver);
MdlSimDriver* simHWGetDriver(rtcore::ModuleManager* mm);
MotorHW* simHWGetMotorHW(rtcore::ModuleManager* mm);
IMUHW* simHWGetIMUHW(rtcore::ModuleManager* mm);
rtcore::ClockHW* simHWGetClockHW(rtcore::ModuleManager* mm);
// Model timestep of the simulation driver, in microseconds (0 if absent).
// Used by RLPipelineRuntime as the fallback control period when
// [control_parameters] controller_dt is not set.
rtcore::CLOCK simHWGetStepPeriod(MdlSimDriver* driver);
void simHWResetSimulation(MdlSimDriver* driver);
// Drop the driver's cached pointers to pipeline control modules. The driver
// is hardware and outlives them, so every rebuild of those modules leaves it
// holding freed memory until this is called.
void simHWInvalidateModuleCache(MdlSimDriver* driver);

void initHardware(rtcore::ModuleManager *mm);
// env_id: index of this environment within a vectorised (EnvPool) run;
// run_seed: the run's seed. Both key MdlSimDriver's force and sensor-noise
// streams, so envs and runs draw different streams. Both default to 0.
void initHardware(rtcore::ModuleManager *mm, bool register_default,
                  bool enable_render, int env_id, unsigned int run_seed = 0);
void cleanupHardware();
void cleanupHardware(rtcore::ModuleManager* mm);

#endif  // SIMHW_HH
