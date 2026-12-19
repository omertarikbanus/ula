/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef _MDLSIMDRIVER_HH
#define _MDLSIMDRIVER_HH

#include <mujoco/mujoco.h>
#include <GLFW/glfw3.h>

#include <cstdio>
#include <array>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "rtcore/Module.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/ClockHW.hh"

#include "hardware/MotorHW.hh"
#include "hardware/IMUHW.hh"
#include "hardware/SimStateProvider.hh"
#include "hardware/SimHW.hh"

#define MDLSIMDRIVER_NAME "MdlSimDriver"

template <typename T>
class FloatingBaseModel;
template <typename T>
class Quadruped;

namespace quadruped {
class MdlStateEstimator;
class MdlLegController;
}  // namespace quadruped

/** \brief Module to interface with MuJoCo simulated quadruped platforms 

  This module implements a simulation driver for MuJoCo-based quadruped
  platforms. Its update() method periodically advances the simulation through
  forward integration after sending joint commands that were set through the
  setJointCommand() method to simulated actuators. Systems states are
  subsequently retrieved from the simulation, and provided through the
  getJointState() and getIMUData() methods.

  Various parameters of this module can be configured through the [simulation]
  configuration table in the ModuleManager database. Please see the example
  simulation.toml for details.
*/
namespace quadruped {
class MdlCtGaitScheduler;
class MdlConvexMPC;
}

class MdlSimDriver : public rtcore::Module, public SimStateProvider {
public:
  MdlSimDriver();
  ~MdlSimDriver() override;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  /** \brief Return the joint state for the indicated motor */
  void getJointState( unsigned int ind, MotorHW::state_t &state );

  /** \brief Sets the enable state for the indicated motor */
  void setJointEnabled( unsigned int ind, bool enabled ) {_enabled[ind] = enabled;};
  /** \brief Retrieves the enable state for the indicated motor */
  bool getJointEnabled( unsigned int ind ) { return _enabled[ind]; };

  /** \brief Sets the gainsm the setpoint and the feedforward torque command for
   * the indicated motor */
  void setJointCommand( unsigned int ind, MotorHW::cmd_t &cmd );
  /** \brief Retrieves the current  command for the indicated motor */
  void getJointCommand( unsigned int ind, MotorHW::cmd_t &cmd );
  
  /** \brief Retrieves the current IMU reading from the simulation */
  bool getIMUData( IMUHW::imudata_t &imu );

  // Returns current simulation time in microseconds
  rtcore::CLOCK readClock() { return _now; };
  SimForceState forceState() const;
  std::array<float, 4> footContactState(float min_normal_force = 0.0f) const;
  std::array<float, 12> footContactForces() const;
  int penalizedCollisionCount() const;
  SimRobotState robotState() const;
  void setRobotState(const SimRobotState& state);
  void addBaseLinearVelocityXY(double dvx, double dvy);
  void setFriction(double mu);
  double groundFriction() const;
  double baseContactForceNorm() const;
  // Bump height (m, peak to peak) of the ground drawn at every later reset.
  // Above zero it needs the "terrain" height field of scene_rough.xml.
  void setTerrainHeight(double height);

  /** Sets the update period, which is also the integration time step
      between updates */
  void setPeriod( rtcore::CLOCK period ) { _period = period; }

  /** Enable or disable gravity in the simulation */
  void setGravityEnabled(bool enabled) { _gravityFlag = enabled; }
  
  /** Get current gravity state */
  bool isGravityEnabled() const { return _gravityFlag; }

  /** Restrict whether TOML-enabled video recording can be used. */
  void setAllowVideoRecord(bool allow) { _allow_video_record = allow; }

  /** Index of this environment within a vectorised (EnvPool) run.
   *
   * Offsets the external-force seed so the N envs of one run draw DIFFERENT
   * disturbance streams. Must be set before ACTIVATE_MODULE, since
   * _createSimulation() (called from init()) is what seeds the RNG. Defaults
   * to 0, which reproduces the pre-existing single-env behaviour exactly.
   */
  /** Index of this environment within a vectorised (EnvPool) run.
   *
   * Set this BEFORE constructing the driver. ModuleManager::addModule() runs
   * init() -> _createSimulation() from inside CREATE_MODULE, so by the time a
   * caller holds the pointer the force RNG is already seeded; a setter would
   * have to re-seed, which rewinds the stream past the onset draw
   * _createSimulation() makes and would silently change every existing
   * single-env result. initHardware() holds g_simhw_mutex across construction,
   * so this static hand-off is safe.
   */
  static void setPendingEnvId(int id) { s_pending_env_id = id; }
  // The run seed (EnvPool's seed), handed off the same way. With the env id it
  // keys the sensor-noise and force streams, so different run seeds draw
  // different noise and pushes.
  static void setPendingRunSeed(unsigned int seed) { s_pending_run_seed = seed; }

  // Mouse interaction methods
  void _handleMouseButton(int button, int action, int mods);
  void _handleMouseMove(double xpos, double ypos);
  void _handleMouseScroll(double xoffset, double yoffset);

  // Keyboard interaction method
  void _handleKeyboard(int key, int scancode, int action, int mods);

  // MuJoCo controller callback method
  void _controllerCallback(const mjModel* m, mjData* d);

  bool getSimBaseState(SimBaseState& out) const override;

  mjModel* model() { return _model; }
  const mjModel* model() const { return _model; }
  mjData* data() { return _data; }
  const mjData* data() const { return _data; }
  rtcore::CLOCK simStepPeriod() const;
  void resetSimulation();
  // Forget the lazily resolved pipeline control modules. This driver is
  // created by initHardware() and survives episode resets, but
  // RLPipelineRuntime deletes and recreates the control modules on every
  // reset, so the cached pointers dangle until they are cleared. The
  // lookups below re-resolve whenever the pointer is null.
  void invalidateModuleCache();
  void setBaseHeight(mjtNum z);
  void setBasePosition(mjtNum x, mjtNum y, mjtNum z);
  void setBaseOrientationQuat(mjtNum w, mjtNum x, mjtNum y, mjtNum z);
  void setLegJointAnglesDeg(mjtNum abad_deg, mjtNum hip_deg, mjtNum knee_deg);

private:
  struct PendingSphere {
    mjtNum pos[3] = {0.0, 0.0, 0.0};
    mjtNum radius = 0.0;
    float rgba[4] = {1.f, 1.f, 1.f, 1.f};
  };

  struct PendingArrow {
    mjtNum pos[3] = {0.0, 0.0, 0.0};
    mjtNum dir[3] = {0.0, 0.0, 0.0};
    mjtNum length = 0.0;
    mjtNum radius = 0.0;
    mjtNum head_radius = 0.0;
    float rgba[4] = {1.f, 1.f, 1.f, 1.f};
  };

  // Static member for MuJoCo controller callback
  static void _controllerCallback_static(const mjModel* m, mjData* d);

  rtcore::CLOCK _now = 0;       // Current simulation time in microseconds
  rtcore::CLOCK _period = 1000; // Current integration time step in microseconds
  rtcore::CLOCK _last_render_time = 0;  // Last time rendering was performed
  rtcore::CLOCK _render_interval_us = 40000;  // Render interval in microseconds
  rtcore::CLOCK _last_video_time = 0;  // Last time video frame was captured
  rtcore::CLOCK _video_interval_us = 41666;  // Video capture interval in microseconds
  int _video_every_steps = 1;
  int _video_step_counter = 0;
  
  // Latest joint state retrieved from the simulation
  MotorHW::state_t _state[12];
  bool _joint_mapping_valid = false;
  int _axis_to_joint[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int _axis_to_actuator[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int _axis_qpos_adr[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int _axis_dof_adr[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int _actuator_to_axis[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  // Cached MuJoCo body ids for go2/knee_1..4 (FR, FL, HR, HL); populated in
  // _createSimulation() and cleared in _destroySimulation().
  std::array<int, 4> _knee_body_ids = {-1, -1, -1, -1};
  // Height field "terrain" and its geom (scene_rough.xml), refilled with
  // random bumps of _terrain_height at every reset; -1 when the model has none.
  int _terrain_hfield = -1;
  int _terrain_geom = -1;
  double _terrain_height = 0.0;
  std::mt19937 _terrain_rng;
  
  // Latest command setting relayed by MotorHW
  MotorHW::cmd_t _cmd[12];
  bool _enabled[12] = {false};

  // Torque commands to be sent to simulated joints
  double  _tau[12];
  float _log_joint_pos_mapped[12] = {};
  float _log_joint_vel_mapped[12] = {};
  float _log_joint_tau_mapped[12] = {};
  float _log_joint_pos_raw_act[12] = {};
  float _log_joint_vel_raw_act[12] = {};
  float _log_joint_tau_raw_act[12] = {};
  float _log_joint_pos_raw_joint[12] = {};
  float _log_joint_vel_raw_joint[12] = {};
  // Simulator truth is evaluator-only telemetry. Controllers must continue to
  // consume the sensor/state-estimator path; these buffers provide a common,
  // controller-independent scoring signal.
  float _log_truth_base_pos[3] = {};
  float _log_truth_base_rpy[3] = {};
  float _log_truth_base_vel_world[3] = {};
  float _log_truth_base_contact_force_norm = 0.f;

  // Latest IMU data
  IMUHW::imudata_t _imu;
  
  // Gravity control flag
  bool _gravityFlag = true;
  
  // Configured gravity values from TOML (stored for use when _gravityFlag is true)
  double _configured_gravity[3] = {0.0, 0.0, -9.81};
  std::vector<mjtNum> _reset_qpos;
  // Half-width (m) of the uniform perturbation applied to the base z at every
  // episode reset. 0 keeps the reset deterministic, so every non-RL pipeline is
  // unaffected; the RL training overlay sets it.
  mjtNum _initial_height_noise = 0.0;
  // Controller-facing sensor corruption. Simulator truth remains available
  // only through evaluator telemetry/SimRobotState and is never modified.
  bool _sensor_noise_enable = false;
  double _joint_position_noise = 0.0;
  double _joint_velocity_noise = 0.0;
  double _imu_orientation_noise = 0.0;
  double _imu_gyro_noise = 0.0;
  double _imu_accel_noise = 0.0;
  unsigned int _sensor_noise_seed = 1001;
  std::mt19937 _sensor_noise_rng;
  double _sensorNoise(double half_width);
  std::vector<mjtNum> _reset_qvel;
  
  // Headless mode flag (no visualization window)
  bool _headless = false;
  bool _step_mode = false;
  bool _step_prompted = false;
  int _step_steps = 1;
  bool _camera_preset = false;
  bool _camera_track = false;
  std::string _camera_track_body;
  mjtNum _camera_track_offset[3] = {0.0, 0.0, 0.0};
  int _camera_track_body_id = -2;

  bool _video_record = false;
  std::string _video_path = "data/current/mujoco_sim.mp4";
  int _video_width = 640;
  int _video_height = 360;
  double _video_fps = 24.0;
  FILE* _video_pipe = nullptr;
  std::vector<unsigned char> _video_rgb;
  bool _render_initialized = false;
  bool _video_offscreen = false;
  bool _glfw_initialized = false;
  void* _osmesa_ctx = nullptr;
  std::vector<unsigned char> _osmesa_buffer;
  bool _callback_registered = false;
  bool _allow_video_record = true;

  bool _viz_enable = true;
  bool _viz_show_body = true;
  bool _viz_show_joints = true;
  bool _viz_show_contacts = true;
  bool _viz_show_foot_cmd = true;
  mjtNum _viz_body_radius = 0.04;
  mjtNum _viz_joint_radius = 0.025;
  mjtNum _viz_contact_radius = 0.02;
  mjtNum _viz_foot_cmd_radius = 0.02;
  float _viz_body_rgba[4] = {1.f, 0.2f, 0.2f, 0.85f};
  float _viz_joint_rgba[4] = {1.f, 0.8f, 0.2f, 0.75f};
  float _viz_contact_rgba[4] = {0.1f, 0.6f, 0.2f, 0.85f};
  float _viz_foot_cmd_rgba[4] = {0.1f, 0.8f, 0.9f, 0.85f};
  float _viz_force_rgba[4] = {0.1f, 0.6f, 1.0f, 0.9f};
  mjtNum _viz_force_scale = 0.02;

  bool _external_force_enable = false;
  std::string _external_force_mode = "off";
  std::string _external_force_body = "go2/base_link_inertia";
  // Frame in which the configured force vector is expressed. "world" keeps
  // the legacy MuJoCo xfrc_applied behaviour. Body-frame modes use the full
  // target-body rotation either at first application or on every callback.
  std::string _external_force_frame = "world";
  mjtNum _external_force[3] = {0.0, 0.0, 0.0};
  mjtNum _external_force_max[3] = {50.0, 50.0, 50.0};
  // Opt-in training sampler; legacy box sampling and fixed evaluations stay unchanged.
  bool _external_force_cardinal = false;
  // Disturbance TYPE. "force" (default) applies a force through xfrc_applied
  // for _on_duration, so the sweep axis is impulse in N.s. "velocity" instead
  // delivers one instantaneous base-velocity kick at the start of each ON
  // window -- legged_gym's `_push_robots` -- so the magnitude parameters are
  // read as m/s and _on_duration only schedules the window, it is not a
  // divisor. All onset, direction, seeding and curriculum machinery is shared.
  std::string _external_force_type = "force";
  // "set" overwrites the base's world x/y velocity (legged_gym semantics);
  // "add" superposes the kick on the current velocity, so the disturbance is
  // measured on top of the commanded gait rather than replacing it.
  std::string _external_push_semantics = "add";
  // Last ON window for which a velocity kick was delivered, so the kick fires
  // once per window instead of every tick.
  long _external_push_last_window = -1;
  std::array<double, 6> _external_force_impulses{{10., 10., 10., 10., 10., 10.}};
  // Monotone ceiling ramp for the cardinal sampler, so one run replaces a chain
  // of per-stage configs. The ceilings apply to all six directions; the
  // boundaries are fractions of _ramp_total_us, the simulated time THIS driver
  // runs for (the driver has no way to learn how many envs exist).
  //
  // The clock is simulated time summed over episodes, deliberately NOT an
  // episode count: early training terminates in a few steps, so an episode
  // counter would race through the low-ceiling stage exactly when the policy
  // most needs it.
  bool _external_force_ramp_enable = false;
  std::vector<double> _external_force_ramp_ceilings;
  std::vector<double> _external_force_ramp_fractions;
  rtcore::CLOCK _external_force_ramp_total_us = 0;
  rtcore::CLOCK _external_force_ramp_us = 0;
  int _external_force_ramp_level = 0;
  double _external_force_noforce_probability = 0.2;
  int _external_force_direction = -1;
  double _external_force_requested_impulse = 0.0;
  mjtNum _external_force_interval = 0.2;
  // On/off (square-wave) pulsing for "fixed" mode. After onset the force is
  // applied for _on_duration s, removed for _off_duration s, and repeats. When
  // _off_duration <= 0 the force stays constantly on (legacy behaviour, keeps
  // the eval sweep unchanged).
  mjtNum _external_force_on_duration = 0.0;
  mjtNum _external_force_off_duration = 0.0;
  // Onset is a GAIT PHASE, not a time. The pulse fires when the scheduler's
  // normalised phase crosses _external_force_onset_phase_target, and only once
  // _external_force_onset_cycle whole cycles have elapsed -- pushing inside the
  // startup transient lands on a body that is already drifting sideways and
  // shows up as a spurious directional survival gap. Nothing here is in
  // seconds, so no gait period has to be measured to place the push.
  //
  // external_force_onset_phase < 0 means "draw U(0,1) every episode reset".
  mjtNum _external_force_onset_phase = -1.0;
  int _external_force_onset_cycle = 3;
  // Test-protocol phase clock used only when the active controller has no gait
  // source (the end-to-end joint-PD policy). Zero disables the fallback.
  double _external_force_fallback_phase_period = 0.0;
  mjtNum _external_force_onset_phase_target = 0.0;
  int _external_force_cycles_elapsed = 0;
  float _external_force_prev_gait_phase = 0.f;
  bool _external_force_have_prev_gait_phase = false;
  bool _external_force_onset_latched = false;
  // Realised onset, latched at the crossing. An OUTPUT, never configured: the
  // pulse train and the evaluation harness's metric windows both need a
  // concrete timestamp for "when the push landed".
  mjtNum _external_force_onset_time = 0.0;
  float _log_external_force_onset_time = 0.f;
  float _log_external_force_onset_phase = 0.f;
  quadruped::MdlCtGaitScheduler* _gait_scheduler = nullptr;
  quadruped::MdlConvexMPC* _convex_mpc = nullptr;
  // Full-cycle phase of whichever gait is running; < 0 when none is active.
  float _gaitPhase() const;
  // MuJoCo sim-clock time (d->time) mirrored for logging. The LogServer stamps
  // rows with wall-clock time on its own thread; onset_time is in SIM time, so
  // logging sim time gives the metrics a consistent axis to window against.
  float _log_sim_time = 0.f;
  unsigned int _external_force_seed = 1;
  // external_force_seed = -1 in the TOML means "seed from entropy": every env
  // and every process draws an independent stream and the run is NOT
  // reproducible. Intended for training only -- the evaluation harness hashes
  // the whole pre-onset log and requires left/right pairs to match exactly.
  bool _external_force_seed_is_random = false;
  int _env_id = 0;
  unsigned int _run_seed = 0;
  // Seeds _external_force_rng from (_external_force_seed, _env_id).
  void _reseedExternalForce();
  void _reseedSensorNoise();
  static int s_pending_env_id;
  static unsigned int s_pending_run_seed;
  mjtNum _external_force_current[3] = {0.0, 0.0, 0.0};
  mjtNum _external_force_applied_world[3] = {0.0, 0.0, 0.0};
  float _log_external_force_applied_world[3] = {0.f, 0.f, 0.f};
  bool _external_force_frame_latched = false;
  mjtNum _external_force_latched_xmat[9] = {
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 0.0, 1.0};
  mjtNum _external_force_next_time = 0.0;
  // Index of the ON window whose random force is currently held, so a random
  // impulse train draws once per pulse rather than once per tick. -1 = none.
  long _external_force_window_index = -1;

  // Adaptive force curriculum (training distribution only; see
  // _updateForceCurriculum). The scale multiplies external_force_max and
  // deliberately PERSISTS across episode resets -- that carry-over is the
  // curriculum. Disabled by default so existing configs are unaffected.
  void _updateForceCurriculum(mjtNum now);
  static constexpr mjtNum kCurriculumSettle = 0.5;  // s to judge a pulse
  bool _curriculum_enable = false;
  bool _curriculum_pending = false;
  mjtNum _curriculum_scale = 0.3;
  mjtNum _curriculum_scale_min = 0.1;
  mjtNum _curriculum_verdict_time = 0.0;
  // Matches the RL env's health band so the verdict means what termination means.
  mjtNum _curriculum_z_min = 0.20;
  mjtNum _curriculum_z_max = 0.75;
  float _log_curriculum_scale = 0.3f;
  int _external_force_body_id = -1;
  std::mt19937 _external_force_rng;

  quadruped::MdlStateEstimator* _viz_state_estimator = nullptr;
  quadruped::MdlLegController* _viz_leg_controller = nullptr;
  Quadruped<float>* _viz_quadruped = nullptr;
  std::unique_ptr<FloatingBaseModel<float>> _viz_model;
  std::vector<PendingSphere> _viz_spheres;
  std::vector<PendingArrow> _viz_arrows;
  
  void _createSimulation();
  void _destroySimulation();
  
  // Forward integrate the simulation for dt seconds
  void _integrate( double dt );
  
  void _readJointStates();
  void _readIMUData();
  int _findJointBySuffix(const std::string& suffix) const;
  int _findActuatorForJoint(int joint_id) const;
  void _buildAxisMapping();
  void _updateVisualization();
  void _appendVisualization();
  void _queueSphere(const mjtNum pos[3], mjtNum radius, const float rgba[4]);
  void _queueArrow(const mjtNum pos[3], const mjtNum dir[3], mjtNum length,
                   mjtNum radius, const float rgba[4]);
  int _resolveExternalForceBodyId() const;
  // Ceiling in force for the given cardinal direction right now: the config's
  // own value, or the ramp's current level when the ramp is enabled.
  double _activeCardinalCeiling(int direction) const;
  void _advanceExternalForceRamp(rtcore::CLOCK dt_us);
  void _updateExternalForce(const mjModel* m, mjData* d);
  void _sampleExternalForceOnset();
  void _updateExternalForceOnsetLatch(const mjData* d);

  void resetCommandState_();
  void _initVideo();
  void _closeVideo();
  void _renderFrame(bool capture_video, bool swap_window);

  mjModel   * _model = nullptr;
  mjData    * _data = nullptr;
  mjvCamera   _cam;  // abstract camera
  mjvOption   _opt;  // visualization options
  mjvScene    _scn;  // abstract scene
  mjrContext  _con;  // custom GPU context
  
  GLFWwindow* _window = nullptr;  // GLFW window for visualization

  // Mouse interaction state
  bool _button_left = false;
  bool _button_middle = false;
  bool _button_right = false;
  double _lastx = 0;
  double _lasty = 0;

  rtcore::LogServer *_logserver = nullptr;
  rtcore::LogAccessor *_qpos_a = nullptr;
  rtcore::LogAccessor *_qvel_a = nullptr;
  rtcore::LogAccessor *_qacc_a = nullptr;
  rtcore::LogAccessor *_ctrl_a = nullptr;
  uintptr_t _logIds[22] = {};

};

#endif
