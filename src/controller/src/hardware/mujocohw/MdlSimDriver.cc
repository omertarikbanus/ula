/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "MdlSimDriver.hh"
#include <stdexcept>

#include <GLFW/glfw3.h>
#ifdef MDL_SIM_OSMESA
#include <GL/osmesa.h>
#include <dlfcn.h>
#endif
#include <mujoco/mjrender.h>
#include <mujoco/mjui.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <cctype>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <sys/select.h>
#include <sys/time.h>

#include "RoughTerrain.hh"
#include "SimClockHW.hh"
#include "rtcore/ModuleManager.hh"
#include "rtcore/quaternion.h"
#include "dynamics/FloatingBaseModel.h"
#include "modules/MdlLegController.hh"

#ifdef MDL_SIM_OSMESA
namespace {

// libOSMesa is loaded on demand rather than linked, because a load-time
// dependency puts OSMesaGetProcAddress into the global symbol namespace.
// MuJoCo's GL loader (mjGladLoadGL) probes that namespace in the order
// eglGetProcAddress, OSMesaGetProcAddress, glXGetProcAddressARB, so it would
// bind GL to OSMesa even in windowed mode, where no OSMesa context is current,
// and mjr_makeContext then fails with "gladLoadGL error".
struct OSMesaApi {
  OSMesaContext (*CreateContextExt)(GLenum, GLint, GLint, GLint,
                                    OSMesaContext) = nullptr;
  GLboolean (*MakeCurrent)(OSMesaContext, void*, GLenum, GLsizei,
                           GLsizei) = nullptr;
  void (*DestroyContext)(OSMesaContext) = nullptr;

  bool loaded() const {
    return CreateContextExt && MakeCurrent && DestroyContext;
  }
};

const OSMesaApi& osmesa() {
  static const OSMesaApi api = [] {
    OSMesaApi a;
    // RTLD_GLOBAL is required: mjGladLoadGL resolves OSMesaGetProcAddress from
    // the global namespace, not from this handle.
    void* lib = dlopen("libOSMesa.so.8", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) lib = dlopen("libOSMesa.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) {
      fprintf(stderr, "MdlSimDriver: dlopen(libOSMesa) failed: %s\n", dlerror());
      return a;
    }
    a.CreateContextExt = reinterpret_cast<decltype(a.CreateContextExt)>(
        dlsym(lib, "OSMesaCreateContextExt"));
    a.MakeCurrent = reinterpret_cast<decltype(a.MakeCurrent)>(
        dlsym(lib, "OSMesaMakeCurrent"));
    a.DestroyContext = reinterpret_cast<decltype(a.DestroyContext)>(
        dlsym(lib, "OSMesaDestroyContext"));
    return a;
  }();
  return api;
}

}  // namespace
#endif
#include "modules/MdlStateEstimator.hh"
#include "modules/MdlCtGaitScheduler.hh"
#include "modules/MdlConvexMPC.hh"

// Comment in/out beyond printf to enable/disable debug messages
#define DBGPRINT(...)  // printf(__VA_ARGS__)

using namespace rtcore;

// Define static members
namespace {
thread_local MdlSimDriver* g_tls_driver = nullptr;
std::atomic<int> g_cb_users{0};
std::mutex g_render_mutex;

// Standard ZYX (yaw-pitch-roll) Euler angles of a unit (w,x,y,z) quaternion,
// i.e. the rpy of R = Rz(yaw) * Ry(pitch) * Rx(roll).
// rtrobot's quaternion::to_euler mixes up the component formulas (its header
// warns the conversion is "not ready") and returns a scrambled decomposition.
// Using it here corrupted the IMU quaternion round-trip in the sensor-noise
// path and the truth_base_rpy log channel: the error is invisible near the
// identity attitude but scrambles large yaw/pitch, e.g. a robot spawned at
// yaw 137 deg was reported with that yaw in the pitch slot.
void quatToRPYZYX(const quaternion::Quaternion<double>& q, double rpy[3]) {
  const double w = q.a(), x = q.b(), y = q.c(), z = q.d();
  rpy[0] = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
  const double sin_pitch = 2.0 * (w * y - z * x);
  rpy[1] = std::asin(std::max(-1.0, std::min(1.0, sin_pitch)));
  rpy[2] = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

constexpr int kNumAxes = 12;
constexpr std::array<const char*, kNumAxes> kAxisJointSuffixes = {
    "abad_1_joint", "hip_1_joint",  "knee_1_joint", "abad_2_joint",
    "hip_2_joint",  "knee_2_joint", "abad_3_joint", "hip_3_joint",
    "knee_3_joint", "abad_4_joint", "hip_4_joint",  "knee_4_joint"};

struct CallbackDriverGuard {
  explicit CallbackDriverGuard(MdlSimDriver* driver) : prev_(g_tls_driver) {
    g_tls_driver = driver;
  }
  ~CallbackDriverGuard() { g_tls_driver = prev_; }
  MdlSimDriver* prev_{nullptr};
};
}  // namespace

namespace {
bool write_all(FILE* pipe, const unsigned char* buf, size_t nbytes) {
  if (!pipe) return false;
  int fd = fileno(pipe);
  if (fd < 0) return false;
  while (nbytes > 0) {
    ssize_t n = ::write(fd, buf, nbytes);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    buf += static_cast<size_t>(n);
    nbytes -= static_cast<size_t>(n);
  }
  return true;
}
}  // namespace

namespace {
bool stdinHasData() {
  fd_set readfds;
  FD_ZERO(&readfds);
  FD_SET(STDIN_FILENO, &readfds);
  timeval timeout{};
  const int result =
      select(STDIN_FILENO + 1, &readfds, nullptr, nullptr, &timeout);
  return result > 0 && FD_ISSET(STDIN_FILENO, &readfds);
}

std::string trimWhitespace(const std::string& input) {
  size_t start = 0;
  while (start < input.size() &&
         std::isspace(static_cast<unsigned char>(input[start]))) {
    ++start;
  }
  size_t end = input.size();
  while (end > start &&
         std::isspace(static_cast<unsigned char>(input[end - 1]))) {
    --end;
  }
  return input.substr(start, end - start);
}

bool parseStepCount(const std::string& input, int* out) {
  if (!out) return false;
  errno = 0;
  char* end = nullptr;
  const long value = std::strtol(input.c_str(), &end, 10);
  if (errno != 0 || end == input.c_str() || *end != '\0') {
    return false;
  }
  if (value <= 0 || value > INT_MAX) {
    return false;
  }
  *out = static_cast<int>(value);
  return true;
}

void copyLogVar(int size, unsigned char* dest, const double* src, int elements) {
  if (!dest || !src || size <= 0 || elements <= 0) {
    return;
  }
  const int expected = elements * static_cast<int>(sizeof(double));
  const int bytes = std::min(size, expected);
  std::memcpy(dest, src, bytes);
  if (size > bytes) {
    std::memset(dest + bytes, 0, size - bytes);
  }
}
}  // namespace

static void _mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
  MdlSimDriver* driver = static_cast<MdlSimDriver*>(glfwGetWindowUserPointer(window));
  if (driver) driver->_handleMouseButton(button, action, mods);
}

void MdlSimDriver::_handleMouseButton(int button, int action, int mods) {
  // Update button state
  if (action == GLFW_PRESS) {
    if (button == GLFW_MOUSE_BUTTON_LEFT) _button_left = true;
    if (button == GLFW_MOUSE_BUTTON_MIDDLE) _button_middle = true;
    if (button == GLFW_MOUSE_BUTTON_RIGHT) _button_right = true;
  } else if (action == GLFW_RELEASE) {
    if (button == GLFW_MOUSE_BUTTON_LEFT) _button_left = false;
    if (button == GLFW_MOUSE_BUTTON_MIDDLE) _button_middle = false;
    if (button == GLFW_MOUSE_BUTTON_RIGHT) _button_right = false;
  }
}

static void _cursorPosCallback(GLFWwindow* window, double xpos, double ypos) {
  MdlSimDriver* driver = static_cast<MdlSimDriver*>(glfwGetWindowUserPointer(window));
  if (driver) driver->_handleMouseMove(xpos, ypos);
}

void MdlSimDriver::_handleMouseMove(double xpos, double ypos) {
  if (!_window) return;

  // Calculate mouse movement
  double dx = xpos - _lastx;
  double dy = ypos - _lasty;
  _lastx = xpos;
  _lasty = ypos;

  // Get window size for proper scaling
  int width, height;
  glfwGetWindowSize(_window, &width, &height);

  // Camera rotation with left mouse button
  if (_button_left && !_button_middle && !_button_right) {
    // Fix: Reverse azimuth direction for intuitive left/right rotation
    _cam.azimuth -= 360.0 * dx / width;
    _cam.elevation -= 180.0 * dy / height;

    // Clamp elevation to reasonable bounds
    if (_cam.elevation > 89.0) _cam.elevation = 89.0;
    if (_cam.elevation < -89.0) _cam.elevation = -89.0;
  } else if (_button_right && !_button_left && !_button_middle) {
    // Camera panning with right mouse button
    double pan_scale = _cam.distance * 0.002;  // Adjusted scale factor

    // Calculate pan vectors in camera-relative coordinates
    double azimuth_rad = _cam.azimuth * M_PI / 180.0;

    // Left/right panning (perpendicular to camera direction) - Fixed direction
    double pan_x = -dx * pan_scale * sin(azimuth_rad);
    double pan_y = dx * pan_scale * cos(azimuth_rad);

    // Up/down panning (always in world Z direction) - Fixed direction
    double pan_z = dy * pan_scale;

    _cam.lookat[0] += pan_x;
    _cam.lookat[1] += pan_y;
    _cam.lookat[2] += pan_z;
  }
}

static void _scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
  MdlSimDriver* driver = static_cast<MdlSimDriver*>(glfwGetWindowUserPointer(window));
  if (driver) driver->_handleMouseScroll(xoffset, yoffset);
}

// Static callback function for GLFW keyboard interaction
static void _keyCallback(GLFWwindow* window, int key, int scancode, int action,
                         int mods) {
  MdlSimDriver* driver = static_cast<MdlSimDriver*>(glfwGetWindowUserPointer(window));
  if (driver) driver->_handleKeyboard(key, scancode, action, mods);
}

void MdlSimDriver::_handleKeyboard(int key, int scancode, int action, int mods) {
  // Handle keyboard input for controlling the simulation
  if (action == GLFW_PRESS || action == GLFW_REPEAT) {
    switch (key) {
      case GLFW_KEY_Q:
      case GLFW_KEY_ESCAPE:
        // Exit the main loop when 'q' is pressed
        DBGPRINT("MdlSimDriver: 'q' key pressed - exiting main loop\n");
        _mgr->exitMainLoop();
        break;
    }
  }
}

void MdlSimDriver::_handleMouseScroll(double xoffset, double yoffset) {
  // Zoom in/out with mouse wheel - scroll up to zoom in
  double zoom_factor = 1.0 - 0.1 * yoffset;
  _cam.distance *= zoom_factor;

  // Clamp distance to reasonable bounds
  if (_cam.distance < 0.1) _cam.distance = 0.1;
  if (_cam.distance > 50.0) _cam.distance = 50.0;
}

int MdlSimDriver::s_pending_env_id = 0;
unsigned int MdlSimDriver::s_pending_run_seed = 0;

MdlSimDriver::MdlSimDriver() : Module(MDLSIMDRIVER_NAME, 0, SINGLE_USER) {
  DBGPRINT("MdlSimDriver::MdlSimDriver\n");
  // Consume the env id published by initHardware() before construction; see
  // setPendingEnvId(). Reset to 0 so a later plain construction (the native
  // binary, tests) cannot inherit a stale index.
  _env_id = s_pending_env_id;
  s_pending_env_id = 0;
  _run_seed = s_pending_run_seed;
  s_pending_run_seed = 0;
  resetCommandState_();
}

MdlSimDriver::~MdlSimDriver() {
  DBGPRINT("MdlSimDriver::~MdlSimDriver\n");
  _destroySimulation();
}

void MdlSimDriver::init() {
  DBGPRINT("MdlSimDriver::init\n");
  _createSimulation();
}

void MdlSimDriver::uninit() {
  DBGPRINT("MdlSimDriver::uninit\n");
  if (_mgr) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  }
  if (_logserver) {
    for (auto& id : _logIds) {
      if (id) {
        _logserver->deleteVar(id);
        id = 0;
      }
    }
  } else {
    for (auto& id : _logIds) {
      id = 0;
    }
  }
  _qpos_a = nullptr;
  _qvel_a = nullptr;
  _qacc_a = nullptr;
  _ctrl_a = nullptr;
  _logserver = nullptr;
  _destroySimulation();
}

void MdlSimDriver::activate() { DBGPRINT("MdlSimDriver::activate\n"); }

void MdlSimDriver::deactivate() { DBGPRINT("MdlSimDriver::deactivate\n"); }

class MujocoStateAccessor : public LogAccessor {
 public:
  MujocoStateAccessor(mjModel* model, mjData* data) : LogAccessor(LOG_DOUBLE, model->nq) {
    _mjmodel = model;
    _mjdata = data;
  }

 protected:
  mjModel* _mjmodel;
  mjData* _mjdata;
};

class MujocoConfigAccessor : public MujocoStateAccessor {
 public:
  MujocoConfigAccessor(mjModel* model, mjData* data) : MujocoStateAccessor(model, data) {}
  virtual ~MujocoConfigAccessor() {}

  void getVar(int size, unsigned char* p) override {
    copyLogVar(size, p, _mjdata->qpos, _mjmodel->nq);
  }
};

// qvel/qacc hold nv entries (qpos holds nq), so the velocity and acceleration
// accessors must not reuse the state accessor's nq-sized array.
class MujocoVelAccessor : public MujocoStateAccessor {
 public:
  MujocoVelAccessor(mjModel* model, mjData* data) : MujocoStateAccessor(model, data) {
    _array_size = model->nv;
  }
  virtual ~MujocoVelAccessor() {}

  void getVar(int size, unsigned char* p) override {
    // Warning: This assumes that mjtNum is double
    copyLogVar(size, p, _mjdata->qvel, _mjmodel->nv);
  }
};

class MujocoAccelAccessor : public MujocoStateAccessor {
 public:
  MujocoAccelAccessor(mjModel* model, mjData* data) : MujocoStateAccessor(model, data) {
    _array_size = model->nv;
  }
  virtual ~MujocoAccelAccessor() {}

  void getVar(int size, unsigned char* p) override {
    // Warning: This assumes that mjtNum is double
    copyLogVar(size, p, _mjdata->qacc, _mjmodel->nv);
  }
};

class MujocoControlAccessor : public MujocoStateAccessor {
 public:
  MujocoControlAccessor(mjModel* model, mjData* data) : MujocoStateAccessor(model, data) {
    _array_size = model->nu;
    _type = LOG_DOUBLE;
  }
  virtual ~MujocoControlAccessor() {}

  void getVar(int size, unsigned char* p) override {
    // Warning: This assumes that mjtNum is double
    copyLogVar(size, p, _mjdata->ctrl, _mjmodel->nu);
  }
};

void MdlSimDriver::update() {
  // DBGPRINT("MdlSimDriver::update %lf\n", _mgr->readTime());

  if (!_logserver) {
    _logserver = dynamic_cast<rtcore::LogServer*>(_mgr->findModule(LOGSERVER_NAME, 0));
  }
  // Resolved here rather than in init(): MdlSimDriver is created by
  // initHardware() before the control modules exist, so the lookup only
  // succeeds once the pipeline is up.
  if (!_gait_scheduler) {
    _gait_scheduler = dynamic_cast<quadruped::MdlCtGaitScheduler*>(
        _mgr->findModule(CTGAITSCHEDULER_NAME, 0));
  }
  if (!_convex_mpc) {
    // static_cast, not dynamic_cast: the envpool build does not compile
    // MdlConvexMPC.cc, so its typeinfo does not exist there and a dynamic_cast
    // fails to link. The lookup is keyed by module name, so anything returned
    // under MPCMODULE_NAME is that type, and both accessors used below are
    // inline in the header.
    _convex_mpc = static_cast<quadruped::MdlConvexMPC*>(
        _mgr->findModule(MPCMODULE_NAME, 0));
  }
  if (_logserver && _logIds[0] == 0) {
    // The simulator-truth channels `common_fall_v1` scores on. Registering them
    // is necessary but NOT sufficient: a variable also has to be named in
    // supervisor.toml's `vars` allow-list or the CSV writer never requests it,
    // and metrics.py then silently falls back to the legacy height band.
    _logIds[17] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 3, "MdlSimDriver", "truth_base_pos",
        reinterpret_cast<unsigned char*>(_log_truth_base_pos));
    _logIds[18] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 3, "MdlSimDriver", "truth_base_rpy",
        reinterpret_cast<unsigned char*>(_log_truth_base_rpy));
    _logIds[19] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 3, "MdlSimDriver", "truth_base_vel_world",
        reinterpret_cast<unsigned char*>(_log_truth_base_vel_world));
    _logIds[20] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 1, "MdlSimDriver", "truth_base_contact_force_norm",
        reinterpret_cast<unsigned char*>(&_log_truth_base_contact_force_norm));
    _qpos_a = new MujocoConfigAccessor(_model, _data);
    _logIds[0] = _logserver->registerVar("MdlSimDriver", "qpos", _qpos_a);
    _qvel_a = new MujocoVelAccessor(_model, _data);
    _logIds[1] = _logserver->registerVar("MdlSimDriver", "qvel", _qvel_a);
    _qacc_a = new MujocoAccelAccessor(_model, _data);
    _logIds[2] = _logserver->registerVar("MdlSimDriver", "qacc", _qacc_a);
    _ctrl_a = new MujocoControlAccessor(_model, _data);
    _logIds[3] = _logserver->registerVar("MdlSimDriver", "ctrl", _ctrl_a);
    _logIds[4] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_pos_mapped",
        reinterpret_cast<unsigned char*>(_log_joint_pos_mapped));
    _logIds[5] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_vel_mapped",
        reinterpret_cast<unsigned char*>(_log_joint_vel_mapped));
    _logIds[6] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_tau_mapped",
        reinterpret_cast<unsigned char*>(_log_joint_tau_mapped));
    _logIds[7] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_pos_raw_act",
        reinterpret_cast<unsigned char*>(_log_joint_pos_raw_act));
    _logIds[8] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_vel_raw_act",
        reinterpret_cast<unsigned char*>(_log_joint_vel_raw_act));
    _logIds[9] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_tau_raw_act",
        reinterpret_cast<unsigned char*>(_log_joint_tau_raw_act));
    _logIds[10] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_pos_raw_joint",
        reinterpret_cast<unsigned char*>(_log_joint_pos_raw_joint));
    _logIds[11] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 12, "MdlSimDriver", "joint_vel_raw_joint",
        reinterpret_cast<unsigned char*>(_log_joint_vel_raw_joint));
    _logIds[12] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 1, "MdlSimDriver", "external_force_onset_time",
        reinterpret_cast<unsigned char*>(&_log_external_force_onset_time));
    _logIds[13] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 1, "MdlSimDriver", "sim_time",
        reinterpret_cast<unsigned char*>(&_log_sim_time));
    _logIds[16] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 1, "MdlSimDriver", "external_force_onset_phase",
        reinterpret_cast<unsigned char*>(&_log_external_force_onset_phase));
    _logIds[14] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 3, "MdlSimDriver", "external_force_applied_world",
        reinterpret_cast<unsigned char*>(
            _log_external_force_applied_world));
    _logIds[15] = _logserver->registerVar(
        rtcore::LOG_FLOAT, 1, "MdlSimDriver", "curriculum_scale",
        reinterpret_cast<unsigned char*>(&_log_curriculum_scale));
    _logIds[21] = _logserver->registerVar(
        rtcore::LOG_INT, 1, "MdlSimDriver", "external_force_ramp_level",
        reinterpret_cast<unsigned char*>(&_external_force_ramp_level));
  }

  if (_step_mode) {
    if (!_headless && _window) {
      glfwPollEvents();
    }
    if (_step_steps <= 0) {
      if (!_step_prompted) {
        std::cout << "[MdlSimDriver] Step mode: ENTER to step, number to step N, q to quit > "
                  << std::flush;
        _step_prompted = true;
      }
      if (!stdinHasData()) {
        return;
      }
      std::string line;
      if (!std::getline(std::cin, line)) {
        _step_mode = false;
        _step_prompted = false;
        std::cout << "[MdlSimDriver] Step mode disabled (stdin closed).\n";
        return;
      }
      const std::string trimmed = trimWhitespace(line);
      if (trimmed.empty()) {
        _step_steps = 1;
      } else if (trimmed == "q" || trimmed == "quit" || trimmed == "exit") {
        _mgr->exitMainLoop();
        return;
      } else {
        int parsed = 0;
        if (!parseStepCount(trimmed, &parsed)) {
          std::cout << "[MdlSimDriver] Step mode: enter a positive integer, ENTER, or q.\n";
          _step_prompted = false;
          return;
        }
        _step_steps = parsed;
      }
      _step_prompted = false;
    }
    --_step_steps;
  }

  _advanceExternalForceRamp(_mgr->getStepPeriod());
  _integrate(CLOCK_TO_SEC(_mgr->getStepPeriod()));

  double sim_time = _data ? _data->time : 0.0;
  _now = sim_time * 1000000;  // Update current simulation time
  _log_sim_time = static_cast<float>(sim_time);  // sim-clock axis for the logs
  if (_data && _model && _model->nq >= 7 && _model->nv >= 3) {
    for (int i = 0; i < 3; ++i) {
      _log_truth_base_pos[i] = static_cast<float>(_data->qpos[i]);
      _log_truth_base_vel_world[i] = static_cast<float>(_data->qvel[i]);
    }
    using quaternion::Quaternion;
    const Quaternion<double> q(_data->qpos[3], _data->qpos[4],
                               _data->qpos[5], _data->qpos[6]);
    double rpy_zyx[3];
    quatToRPYZYX(quaternion::normalize(q), rpy_zyx);
    _log_truth_base_rpy[0] = static_cast<float>(rpy_zyx[0]);
    _log_truth_base_rpy[1] = static_cast<float>(rpy_zyx[1]);
    _log_truth_base_rpy[2] = static_cast<float>(rpy_zyx[2]);
    _log_truth_base_contact_force_norm =
        static_cast<float>(baseContactForceNorm());
  }

  if (!_headless && _window && glfwWindowShouldClose(_window) != 0) {
    _mgr->exitMainLoop();
  }

  // Episode resets rewind MuJoCo simulation time to 0.
  // Keep render/video schedulers monotonic across those rewinds so capture does
  // not stall after the first short episode.
  if (_now < _last_render_time) {
    _last_render_time = _now;
  }
  if (_now < _last_video_time) {
    _last_video_time = 0;
  }

  bool need_visual = !_headless && _window &&
                     (_now - _last_render_time > _render_interval_us);
  bool need_video = _video_record && _render_initialized &&
                    ((_last_video_time == 0) ||
                     (_now - _last_video_time >= _video_interval_us));

  if (need_visual) {
    _last_render_time += _render_interval_us;
  }
  if (need_video) {
    _last_video_time = _now;
  }

  if (need_visual || need_video) {
    _renderFrame(need_video, need_visual);
  }

  _readJointStates();
  _readIMUData();
  // usleep(1000);
}

void MdlSimDriver::getJointState(unsigned int ind, MotorHW::state_t& state) {
  state = _state[ind];
}

void MdlSimDriver::setJointCommand(unsigned int ind, MotorHW::cmd_t& cmd) {
  _cmd[ind] = cmd;
}

void MdlSimDriver::getJointCommand(unsigned int ind, MotorHW::cmd_t& cmd) {
  cmd = _cmd[ind];
}

bool MdlSimDriver::getIMUData(IMUHW::imudata_t& imu) {
  if (imu.t == _imu.t) return false;
  imu = _imu;
  return true;
}

void MdlSimDriver::_reseedExternalForce() {
  // Seeding policy:
  //   external_force_seed = -1 -> entropy; every env and every process gets
  //     an independent stream. Training only: the run is not reproducible.
  //   otherwise               -> keyed on (_external_force_seed, _run_seed,
  //     _env_id): the N envs of one vectorised run and different run seeds
  //     draw DIFFERENT streams while the run as a whole stays reproducible.
  if (_external_force_seed_is_random) {
    std::random_device rd;
    _external_force_rng.seed(rd());
  } else {
    std::seed_seq seq{_external_force_seed, _run_seed,
                      static_cast<unsigned int>(_env_id)};
    _external_force_rng.seed(seq);
  }
}

void MdlSimDriver::_createSimulation() {
  DBGPRINT("MdlSimDriver::_createSimulation\n");

  // Load MuJoCo model
  char error[1000] = "Could not load binary model";
  std::string model_path = "/app/src/controller/models/go2/scene.xml";

  // Read simulation configuration from TOML
  ConfigTable simConfig;
  bool hasSimConfig = _mgr->getConfigTable("simulation", simConfig);
  DBGPRINT("MdlSimDriver: Simulation config %s\n", hasSimConfig ? "found" : "not found");

  double gravity[3] = {0.0, 0.0, -9.81};
  double initial_position[3] = {0.0, 0.0, 0.5};
  double initial_roll = 0.0, initial_pitch = 0.0, initial_yaw = 0.0;
  double framerate = 10.0;
  bool have_initial_leg_joint_deg = false;
  double initial_abad_deg = 0.0;
  double initial_hip_deg = 0.0;
  double initial_knee_deg = 0.0;

  if (hasSimConfig) {
    // Check if the model path is specified in the configuration
    std::string config_path = simConfig.getString("model_path");
    if (config_path.size() > 0) {
      model_path = config_path;
      DBGPRINT("MdlSimDriver: Using configured model path: %s\n", model_path);
    } else {
      DBGPRINT("MdlSimDriver: Using default model path: %s\n", model_path);
    }
  }

  _model = mj_loadXML(model_path.c_str(), 0, error, 1000);
  if (!_model) _mgr->fatalError("MdlSimDriver", "Load model error: %s", error);

  _data = mj_makeData(_model);
  static constexpr const char* kKneeBodyNames[4] = {
      "go2/knee_1", "go2/knee_2", "go2/knee_3", "go2/knee_4"};
  for (int leg = 0; leg < 4; ++leg) {
    _knee_body_ids[leg] = mj_name2id(_model, mjOBJ_BODY, kKneeBodyNames[leg]);
  }
  _terrain_hfield = mj_name2id(_model, mjOBJ_HFIELD, "terrain");
  _terrain_geom = mj_name2id(_model, mjOBJ_GEOM, "terrain");
  if (_terrain_hfield >= 0) {
    // FillRoughTerrain places the grid by the geom's position alone.
    const mjtNum* q = _terrain_geom >= 0 ? _model->geom_quat + 4 * _terrain_geom
                                         : nullptr;
    if (!q || _model->geom_dataid[_terrain_geom] != _terrain_hfield ||
        _model->geom_bodyid[_terrain_geom] != 0 || q[0] != 1.0 || q[1] != 0.0 ||
        q[2] != 0.0 || q[3] != 0.0) {
      throw std::runtime_error(
          "height field 'terrain' needs an unrotated world geom named 'terrain'");
    }
    std::seed_seq seq{_run_seed, static_cast<unsigned int>(_env_id), 0x7e44a1u};
    _terrain_rng.seed(seq);
  }

  if (hasSimConfig) {
    ConfigArray gravityArray;
    if (simConfig.getArray("gravity", gravityArray)) {
      if (gravityArray.size() >= 3) {
        gravity[0] = gravityArray.getDoubleAt(0, gravity[0]);
        gravity[1] = gravityArray.getDoubleAt(1, gravity[1]);
        gravity[2] = gravityArray.getDoubleAt(2, gravity[2]);
        DBGPRINT("MdlSimDriver: Using configured gravity: [%.3f, %.3f, %.3f]\n",
                 gravity[0], gravity[1], gravity[2]);
      } else {
        DBGPRINT("MdlSimDriver: Warning - gravity array has %d elements, expected 3\n",
                 gravityArray.size());
      }
    }

    ConfigArray posArray;
    if (simConfig.getArray("initial_position", posArray)) {
      if (posArray.size() >= 3) {
        initial_position[0] = posArray.getDoubleAt(0, initial_position[0]);
        initial_position[1] = posArray.getDoubleAt(1, initial_position[1]);
        initial_position[2] = posArray.getDoubleAt(2, initial_position[2]);
        DBGPRINT("MdlSimDriver: Using configured initial position: [%.3f, %.3f, %.3f]\n",
                 initial_position[0], initial_position[1], initial_position[2]);
      } else {
        DBGPRINT(
            "MdlSimDriver: Warning - initial_position array has %d elements, expected "
            "3\n",
            posArray.size());
      }
    }
    // ConfigTable::getDouble returns the value; the result must be assigned
    // (these calls previously discarded it, silently ignoring the configured
    // initial orientation).
    initial_roll = simConfig.getDouble("initial_roll", initial_roll);
    initial_pitch = simConfig.getDouble("initial_pitch", initial_pitch);
    initial_yaw = simConfig.getDouble("initial_yaw", initial_yaw);
    DBGPRINT(
        "MdlSimDriver: Using configured initial orientation: roll=%.1f°, pitch=%.1f°, "
        "yaw=%.1f°\n",
        initial_roll, initial_pitch, initial_yaw);

    framerate = simConfig.getDouble("framerate", framerate);
    DBGPRINT("MdlSimDriver: Using configured framerate: %.1f fps\n", framerate);

    _headless = simConfig.getBool("headless", _headless);
    DBGPRINT("MdlSimDriver: Headless mode %s\n", _headless ? "enabled" : "disabled");

    _video_record = simConfig.getBool("video_record", _video_record);
    _video_path = simConfig.getString("video_path", _video_path);
    _video_width = static_cast<int>(simConfig.getInt("video_width", _video_width));
    _video_height = static_cast<int>(simConfig.getInt("video_height", _video_height));
    _video_fps = simConfig.getDouble("video_fps", _video_fps);
    if (_video_width <= 0 || _video_height <= 0) {
      _video_record = false;
      DBGPRINT("MdlSimDriver: Invalid video dimensions; disabling video\n");
    }
    if (!_allow_video_record) {
      _video_record = false;
      DBGPRINT("MdlSimDriver: Video recording disabled for this env instance\n");
    }
    if (_video_fps <= 0.0) {
      _video_fps = framerate;
    }

    _step_mode = simConfig.getBool("step_mode", _step_mode);
    if (_step_mode) {
      _step_steps = static_cast<int>(simConfig.getInt("step_steps", _step_steps));
      if (_step_steps < 1) {
        _step_steps = 1;
      }
      DBGPRINT("MdlSimDriver: Step mode enabled\n");
    }

    _camera_preset = simConfig.getBool("camera_use_preset", _camera_preset);
    _camera_track = simConfig.getBool("camera_track", _camera_track);
    _camera_track_body =
        simConfig.getString("camera_track_body", _camera_track_body);
    auto read_vec3 = [&](const char* key, mjtNum vec[3]) {
      ConfigArray vec_arr;
      if (!simConfig.getArray(key, vec_arr)) return;
      if (vec_arr.size() < 3) return;
      for (int i = 0; i < 3; ++i) {
        vec[i] = vec_arr.getDoubleAt(i, vec[i]);
      }
    };
    read_vec3("camera_track_offset", _camera_track_offset);

    _viz_enable = simConfig.getBool("viz_enable", _viz_enable);
    _viz_show_body = simConfig.getBool("viz_show_body", _viz_show_body);
    _viz_show_joints = simConfig.getBool("viz_show_joints", _viz_show_joints);
    _viz_show_contacts = simConfig.getBool("viz_show_contacts", _viz_show_contacts);
    _viz_show_foot_cmd =
        simConfig.getBool("viz_show_foot_cmd", _viz_show_foot_cmd);
    _viz_body_radius = simConfig.getDouble("viz_body_radius", _viz_body_radius);
    _viz_joint_radius = simConfig.getDouble("viz_joint_radius", _viz_joint_radius);
    _viz_contact_radius = simConfig.getDouble("viz_contact_radius", _viz_contact_radius);
    _viz_foot_cmd_radius =
        simConfig.getDouble("viz_foot_cmd_radius", _viz_foot_cmd_radius);
    _viz_force_scale = simConfig.getDouble("viz_force_scale", _viz_force_scale);

    auto read_rgba = [&](const char* key, float rgba[4]) {
      ConfigArray rgba_arr;
      if (!simConfig.getArray(key, rgba_arr)) return;
      if (rgba_arr.size() < 4) return;
      for (int i = 0; i < 4; ++i) {
        rgba[i] = static_cast<float>(rgba_arr.getDoubleAt(i, rgba[i]));
      }
    };
    read_rgba("viz_body_rgba", _viz_body_rgba);
    read_rgba("viz_joint_rgba", _viz_joint_rgba);
    read_rgba("viz_contact_rgba", _viz_contact_rgba);
    read_rgba("viz_foot_cmd_rgba", _viz_foot_cmd_rgba);
    read_rgba("viz_force_rgba", _viz_force_rgba);

    _external_force_enable =
        simConfig.getBool("external_force_enable", _external_force_enable);
    _external_force_mode =
        simConfig.getString("external_force_mode", _external_force_mode);
    _external_force_type =
        simConfig.getString("external_force_type", _external_force_type);
    _external_push_semantics =
        simConfig.getString("external_push_semantics", _external_push_semantics);
    if (_external_force_type != "force" && _external_force_type != "velocity") {
      std::cerr << "MdlSimDriver: unknown external_force_type '"
                << _external_force_type << "', falling back to 'force'\n";
      _external_force_type = "force";
    }
    if (_external_push_semantics != "set" && _external_push_semantics != "add") {
      std::cerr << "MdlSimDriver: unknown external_push_semantics '"
                << _external_push_semantics << "', falling back to 'add'\n";
      _external_push_semantics = "add";
    }
    _external_force_body =
        simConfig.getString("external_force_body", _external_force_body);
    _external_force_frame =
        simConfig.getString("external_force_frame", _external_force_frame);
    read_vec3("external_force", _external_force);
    read_vec3("external_force_max", _external_force_max);

    // Unit-mismatch guard. MUST sit after the magnitudes are parsed: placed
    // earlier it silently validates the previous/default values instead.
    // Several training configs %include a base file and override
    // external_force_max with values in NEWTONS. If such a config ever
    // inherits type="velocity", those numbers would be read as m/s and inject
    // absurd kicks. A Go2 push is O(1) m/s; anything past this bound is a
    // misconfiguration, not an experiment, so fail loudly instead of training
    // against nonsense.
    if (_external_force_type == "velocity") {
      // 20 m/s, not 10: the v1 evaluation grid runs to exactly 10.0 m/s and
      // must not sit on the boundary. This still catches every force value
      // a config could inherit (40, 100, 200, 500 N).
      constexpr double kMaxPlausiblePushMps = 20.0;
      // Only the key the active mode actually reads. "fixed" uses
      // external_force; "random" uses external_force_max. Checking both would
      // reject every fixed-mode velocity cell, because external_force_max is
      // inherited from the base config in Newtons and simply goes unused.
      const double* mag = (_external_force_mode == "random")
                              ? _external_force_max
                              : _external_force;
      const double worst = std::max({std::abs(mag[0]), std::abs(mag[1]),
                                     std::abs(mag[2])});
      if (worst > kMaxPlausiblePushMps) {
        throw std::runtime_error(
            "MdlSimDriver: external_force_type=\"velocity\" but a magnitude of " +
            std::to_string(worst) +
            " was configured. These keys are read as m/s for a velocity kick; "
            "this looks like a force value in Newtons inherited from an included "
            "config. Set external_force/external_force_max in m/s, or set "
            "external_force_type=\"force\".");
      }
    }
    _external_force_cardinal = simConfig.getBool("external_force_cardinal", false);
    ConfigArray directional_impulses;
    if (simConfig.getArray("external_force_impulses", directional_impulses)) {
      if (directional_impulses.size() != 6) {
        throw std::runtime_error("external_force_impulses requires fwd,back,left,right,up,down (6 values in N.s)");
      }
      for (int i = 0; i < 6; ++i) {
        const double value = directional_impulses.getDoubleAt(i, -1.0);
        if (!std::isfinite(value) || value < 0.0) {
          throw std::runtime_error("external_force_impulses must be finite and nonnegative");
        }
        _external_force_impulses[i] = value;
      }
    }
    // Ceiling ramp. Replaces the v4->v9 chain of one config per ceiling with a
    // single run: the sampler's ceiling steps up at fixed fractions of training.
    _external_force_ramp_enable =
        simConfig.getBool("external_force_ramp_enable", false);
    if (_external_force_ramp_enable) {
      ConfigArray ramp_ceilings, ramp_fractions;
      if (!simConfig.getArray("external_force_ramp_ceilings", ramp_ceilings) ||
          ramp_ceilings.size() < 1) {
        throw std::runtime_error(
            "external_force_ramp_enable requires external_force_ramp_ceilings "
            "(at least one ceiling, in m/s under external_force_type=velocity)");
      }
      _external_force_ramp_ceilings.clear();
      for (int i = 0; i < ramp_ceilings.size(); ++i) {
        const double value = ramp_ceilings.getDoubleAt(i, -1.0);
        if (!std::isfinite(value) || value < 0.0) {
          throw std::runtime_error(
              "external_force_ramp_ceilings must be finite and nonnegative");
        }
        // Monotone by construction: a ramp that steps DOWN is a curriculum
        // going backwards, and is far more likely to be a typo than intent.
        if (i > 0 && value < _external_force_ramp_ceilings.back()) {
          throw std::runtime_error(
              "external_force_ramp_ceilings must be non-decreasing");
        }
        _external_force_ramp_ceilings.push_back(value);
      }
      simConfig.getArray("external_force_ramp_fractions", ramp_fractions);
      if (static_cast<size_t>(ramp_fractions.size()) + 1 !=
          _external_force_ramp_ceilings.size()) {
        throw std::runtime_error(
            "external_force_ramp_fractions must have exactly one fewer entry "
            "than external_force_ramp_ceilings (they are the boundaries "
            "between consecutive ceilings)");
      }
      _external_force_ramp_fractions.clear();
      for (int i = 0; i < ramp_fractions.size(); ++i) {
        const double value = ramp_fractions.getDoubleAt(i, -1.0);
        if (!std::isfinite(value) || value <= 0.0 || value >= 1.0) {
          throw std::runtime_error(
              "external_force_ramp_fractions must lie strictly in (0,1)");
        }
        if (i > 0 && value <= _external_force_ramp_fractions.back()) {
          throw std::runtime_error(
              "external_force_ramp_fractions must be strictly increasing");
        }
        _external_force_ramp_fractions.push_back(value);
      }
      if (simConfig.exists("external_force_ramp_total_steps")) {
        throw std::runtime_error(
            "external_force_ramp_total_steps was replaced by "
            "external_force_ramp_total_time, in simulated seconds");
      }
      const double ramp_total_time =
          simConfig.getDouble("external_force_ramp_total_time", 0.0);
      _external_force_ramp_total_us =
          std::isfinite(ramp_total_time)
              ? static_cast<rtcore::CLOCK>(std::llround(ramp_total_time * 1e6))
              : 0;
      if (_external_force_ramp_total_us <= 0) {
        throw std::runtime_error(
            "external_force_ramp_enable requires external_force_ramp_total_time "
            "> 0: the simulated seconds this environment trains for, i.e. "
            "total_timesteps / num_envs * policy step. It is per-env because "
            "the driver cannot know how many environments the trainer built");
      }
      // The ramp IS the cardinal sampler's ceiling schedule; without cardinal
      // it would silently do nothing, the same failure the curriculum guard
      // below exists to prevent.
      if (!_external_force_cardinal) {
        throw std::runtime_error(
            "external_force_ramp_enable requires external_force_cardinal: the "
            "ramp drives the cardinal per-direction ceilings and the box "
            "sampler never reads them");
      }
    }
    _external_force_noforce_probability = simConfig.getDouble("external_force_noforce_probability", 0.2);
    if (!std::isfinite(_external_force_noforce_probability) ||
        _external_force_noforce_probability < 0.0 || _external_force_noforce_probability > 1.0) {
      throw std::runtime_error("external_force_noforce_probability must lie in [0,1]");
    }
    _external_force_interval = simConfig.getDouble("external_force_interval",
                                                   _external_force_interval);
    _curriculum_enable = simConfig.getBool("external_force_curriculum_enable",
                                           _curriculum_enable);
    _curriculum_scale = simConfig.getDouble("external_force_curriculum_start",
                                            _curriculum_scale);
    _curriculum_scale_min = simConfig.getDouble(
        "external_force_curriculum_min", _curriculum_scale_min);
    // The cardinal sampler draws from its own per-direction ceilings and never
    // reads _curriculum_scale. Accepting both would let a config advertise a
    // curriculum that silently does nothing -- the mirror image of the bug in
    // docs/force_curriculum_scale_bug.md. Refuse instead of training a lie.
    if (_external_force_cardinal && _curriculum_enable) {
      throw std::runtime_error(
          "external_force_cardinal and external_force_curriculum_enable are "
          "mutually exclusive: cardinal ceilings come from "
          "external_force_impulses, which the curriculum scale does not touch");
    }
    _external_force_on_duration = simConfig.getDouble(
        "external_force_on_duration", _external_force_on_duration);
    _external_force_off_duration = simConfig.getDouble(
        "external_force_off_duration", _external_force_off_duration);
    _external_force_onset_phase = simConfig.getDouble(
        "external_force_onset_phase", _external_force_onset_phase);
    _external_force_onset_cycle = static_cast<int>(simConfig.getInt(
        "external_force_onset_cycle",
        static_cast<int64_t>(_external_force_onset_cycle)));
    _external_force_fallback_phase_period = simConfig.getDouble(
        "external_force_fallback_phase_period",
        _external_force_fallback_phase_period);
    // -1 (or any negative value) means "seed from entropy" -- see the header.
    // Read as signed first: casting -1 straight to unsigned would silently
    // become 4294967295 and look like an ordinary fixed seed.
    const int64_t seed_cfg = simConfig.getInt(
        "external_force_seed", static_cast<int64_t>(_external_force_seed));
    _external_force_seed_is_random = (seed_cfg < 0);
    _external_force_seed =
        _external_force_seed_is_random ? 0u : static_cast<unsigned int>(seed_cfg);
    _initial_height_noise =
        simConfig.getDouble("initial_height_noise", _initial_height_noise);
    _sensor_noise_enable =
        simConfig.getBool("sensor_noise_enable", _sensor_noise_enable);
    _joint_position_noise = simConfig.getDouble(
        "sensor_joint_position_noise", _joint_position_noise);
    _joint_velocity_noise = simConfig.getDouble(
        "sensor_joint_velocity_noise", _joint_velocity_noise);
    _imu_orientation_noise = simConfig.getDouble(
        "sensor_imu_orientation_noise", _imu_orientation_noise);
    _imu_gyro_noise =
        simConfig.getDouble("sensor_imu_gyro_noise", _imu_gyro_noise);
    _imu_accel_noise =
        simConfig.getDouble("sensor_imu_accel_noise", _imu_accel_noise);
    _sensor_noise_seed = static_cast<unsigned int>(simConfig.getInt(
        "sensor_noise_seed", static_cast<int64_t>(_sensor_noise_seed)));
    _reseedSensorNoise();
    // A deliberately explicit evaluation-only surface override.  The default
    // -1 preserves the MuJoCo model's nominal contact parameters; a positive
    // value applies the same coefficient to every geom, matching the PD
    // task's setFriction implementation and making cross-arm robustness cells
    // use one physical surface rather than controller-specific randomisation.
    const double evaluation_friction =
        simConfig.getDouble("evaluation_friction", -1.0);
    if (std::isfinite(evaluation_friction) && evaluation_friction >= 0.0) {
      setFriction(evaluation_friction);
    }

    _external_force_mode = trimWhitespace(_external_force_mode);
    std::transform(_external_force_mode.begin(), _external_force_mode.end(),
                   _external_force_mode.begin(), [](unsigned char c) {
                     return static_cast<char>(std::tolower(c));
                   });
    if (_external_force_mode.empty() || _external_force_mode == "off") {
      _external_force_mode = "off";
      _external_force_enable = false;
    }

    _external_force_frame = trimWhitespace(_external_force_frame);
    std::transform(_external_force_frame.begin(), _external_force_frame.end(),
                   _external_force_frame.begin(), [](unsigned char c) {
                     return static_cast<char>(std::tolower(c));
                   });
    if (_external_force_frame != "world" &&
        _external_force_frame != "body_latched_at_onset" &&
        _external_force_frame != "body_continuous") {
      std::fprintf(
          stderr,
          "MdlSimDriver: invalid external_force_frame '%s'; expected "
          "'world', 'body_latched_at_onset', or 'body_continuous'. Falling "
          "back to 'world'.\n",
          _external_force_frame.c_str());
      _external_force_frame = "world";
    }
    if (_external_force_interval <= 0.0) {
      _external_force_interval = 0.2;
    }
    if (_external_force_on_duration < 0.0) {
      _external_force_on_duration = 0.0;
    }
    if (_external_force_off_duration < 0.0) {
      _external_force_off_duration = 0.0;
    }
    if (_external_force_onset_phase >= 1.0) {
      _external_force_onset_phase = -1.0;
    }
  if (_external_force_onset_cycle < 0) {
    _external_force_onset_cycle = 0;
  }
  if (!std::isfinite(_external_force_fallback_phase_period) ||
      _external_force_fallback_phase_period < 0.0) {
    _external_force_fallback_phase_period = 0.0;
  }
    _reseedExternalForce();
    _external_force_next_time = 0.0;
    _external_force_window_index = -1;
    _external_push_last_window = -1;
  }
  _external_force_frame_latched = false;
  for (int i = 0; i < 3; ++i) {
    _external_force_applied_world[i] = 0.0;
    _log_external_force_applied_world[i] = 0.f;
  }
  _sampleExternalForceOnset();

  _external_force_body_id = _resolveExternalForceBodyId();
  if (_external_force_enable && _external_force_body_id < 0) {
    DBGPRINT("MdlSimDriver: Warning - external_force_body '%s' not found\n",
             _external_force_body.c_str());
  }

  bool applied_keyframe = false;
  bool override_keyframe_pose = false;
  if (hasSimConfig) {
    std::string keyframe_name = simConfig.getString("initial_keyframe", "");
    int keyframe_id = static_cast<int>(simConfig.getInt("initial_keyframe_id", -1));
    override_keyframe_pose = simConfig.getBool("override_keyframe_pose", false);

    int resolved_id = -1;
    if (!keyframe_name.empty()) {
      resolved_id = mj_name2id(_model, mjOBJ_KEY, keyframe_name.c_str());
      if (resolved_id < 0) {
        DBGPRINT("MdlSimDriver: Warning - keyframe '%s' not found\n", keyframe_name);
      }
    } else if (keyframe_id >= 0) {
      if (keyframe_id < _model->nkey) {
        resolved_id = keyframe_id;
      } else {
        DBGPRINT("MdlSimDriver: Warning - keyframe_id %d out of range (nkey=%d)\n",
                 keyframe_id, _model->nkey);
      }
    }

    if (resolved_id >= 0) {
      mj_resetDataKeyframe(_model, _data, resolved_id);
      applied_keyframe = true;
      DBGPRINT("MdlSimDriver: Applied keyframe %d\n", resolved_id);
    }
  }

  // Store configured gravity values for use in _integrate()
  _configured_gravity[0] = gravity[0];
  _configured_gravity[1] = gravity[1];
  _configured_gravity[2] = gravity[2];

  // Calculate render interval in microseconds from framerate
  _render_interval_us = (CLOCK)(1000000.0 / framerate);
  DBGPRINT("MdlSimDriver: Render interval set to %ld microseconds\n",
           _render_interval_us);
  _video_interval_us = (CLOCK)(1000000.0 / _video_fps);
  if (_model) {
    const double step = _model->opt.timestep;
    if (step > 0.0 && _video_fps > 0.0) {
      int every = static_cast<int>(std::round(1.0 / (_video_fps * step)));
      _video_every_steps = std::max(1, every);
    } else {
      _video_every_steps = 1;
    }
  }

  bool apply_pose = !applied_keyframe || override_keyframe_pose;
  if (apply_pose) {
    _data->qpos[0] = initial_position[0];  // X pos
    _data->qpos[1] = initial_position[1];  // Y pos
    _data->qpos[2] = initial_position[2];  // Z pos

    // Convert angles from degrees to radians and calculate quaternion
    double pitch_rad = initial_pitch * M_PI / 180.0;
    double roll_rad = initial_roll * M_PI / 180.0;
    double yaw_rad = initial_yaw * M_PI / 180.0;

    // Calculate quaternion components for combined rotation
    double cp = cos(pitch_rad / 2.0);
    double sp = sin(pitch_rad / 2.0);
    double cr = cos(roll_rad / 2.0);
    double sr = sin(roll_rad / 2.0);
    double cy = cos(yaw_rad / 2.0);
    double sy = sin(yaw_rad / 2.0);

    // Combined quaternion: q = qz * qy * qx (yaw * pitch * roll)
    _data->qpos[3] = cr * cp * cy + sr * sp * sy;  // w
    _data->qpos[4] = sr * cp * cy - cr * sp * sy;  // x (roll component)
    _data->qpos[5] = cr * sp * cy + sr * cp * sy;  // y (pitch component)
    _data->qpos[6] = cr * cp * sy - sr * sp * cy;  // z (yaw component)
  }

  if (hasSimConfig) {
    ConfigArray qposArray;
    if (simConfig.getArray("initial_qpos", qposArray)) {
      if (qposArray.size() == _model->nq) {
        for (int i = 0; i < _model->nq; ++i) {
          _data->qpos[i] = qposArray.getDoubleAt(i, _data->qpos[i]);
        }
        DBGPRINT("MdlSimDriver: Applied initial_qpos array\n");
      } else if (qposArray.size() > 0) {
        DBGPRINT(
            "MdlSimDriver: Warning - initial_qpos has %d elements, expected %d\n",
            qposArray.size(), _model->nq);
      }
    }

    ConfigArray jointNames;
    ConfigArray jointPositions;
    if (simConfig.getArray("initial_joint_names", jointNames) &&
        simConfig.getArray("initial_joint_positions", jointPositions)) {
      int count = std::min(jointNames.size(), jointPositions.size());
      for (int i = 0; i < count; ++i) {
        std::string joint_name = jointNames.getStringAt(i, "");
        double joint_pos = jointPositions.getDoubleAt(i, 0.0);
        if (joint_name.empty()) continue;

        int joint_id = mj_name2id(_model, mjOBJ_JOINT, joint_name.c_str());
        if (joint_id < 0) {
          DBGPRINT("MdlSimDriver: Warning - joint '%s' not found\n", joint_name);
          continue;
        }

        int qpos_adr = _model->jnt_qposadr[joint_id];
        int jnt_type = _model->jnt_type[joint_id];
        if (jnt_type == mjJNT_HINGE || jnt_type == mjJNT_SLIDE) {
          _data->qpos[qpos_adr] = joint_pos;
        } else {
          DBGPRINT(
              "MdlSimDriver: Warning - joint '%s' is not hinge/slide, skipping\n",
              joint_name);
        }
      }
    }

    ConfigArray legJointDeg;
    if (simConfig.getArray("initial_leg_joint_deg", legJointDeg)) {
      if (legJointDeg.size() >= 3) {
        initial_abad_deg = legJointDeg.getDoubleAt(0, 0.0);
        initial_hip_deg = legJointDeg.getDoubleAt(1, 0.0);
        initial_knee_deg = legJointDeg.getDoubleAt(2, 0.0);
        have_initial_leg_joint_deg = true;
        DBGPRINT("MdlSimDriver: Parsed initial_leg_joint_deg\n");
      } else {
        DBGPRINT(
            "MdlSimDriver: Warning - initial_leg_joint_deg has %d elements, expected 3\n",
            legJointDeg.size());
      }
    }
  }

  _buildAxisMapping();

  if (have_initial_leg_joint_deg) {
    setLegJointAnglesDeg(initial_abad_deg, initial_hip_deg, initial_knee_deg);
  }

  // Apply gravity configuration to model
  _model->opt.gravity[0] = gravity[0];
  _model->opt.gravity[1] = gravity[1];
  _model->opt.gravity[2] = gravity[2];

  // Forward the simulation state to ensure consistency
  mj_forward(_model, _data);
  _reset_qpos.assign(_data->qpos, _data->qpos + _model->nq);
  _reset_qvel.assign(_data->qvel, _data->qvel + _model->nv);

#ifndef MDL_SIM_OSMESA
  if (_headless && _video_record) {
    fprintf(stderr,
            "MdlSimDriver: video_record requested with headless=true, but this build has no OSMesa support. "
            "Disabling video capture.\n");
    _video_record = false;
  }
#endif

  const bool need_render = (!_headless) || _video_record;
  if (need_render) {
    if (!_headless) {
      setenv("MUJOCO_GL", "glfw", 1);
      if (!glfwInit()) _mgr->fatalError("MdlSimDriver", "Could not initialize GLFW");
      _glfw_initialized = true;

      int win_w = _video_record ? _video_width : 640;
      int win_h = _video_record ? _video_height : 480;
      _window = glfwCreateWindow(win_w, win_h, "MuJoCo Simulation", NULL, NULL);
      if (!_window) {
        glfwTerminate();
        _mgr->fatalError("MdlSimDriver", "Could not create GLFW window");
      }
      _last_render_time = 0;

      glfwMakeContextCurrent(_window);
      glfwSwapInterval(1);
    } else {
#ifdef MDL_SIM_OSMESA
      setenv("MUJOCO_GL", "osmesa", 1);
      if (!osmesa().loaded()) {
        _mgr->fatalError("MdlSimDriver", "libOSMesa could not be loaded");
      }
      _osmesa_ctx = osmesa().CreateContextExt(OSMESA_RGBA, 16, 0, 0, nullptr);
      if (!_osmesa_ctx) {
        _mgr->fatalError("MdlSimDriver", "OSMesaCreateContextExt failed");
      }
      _osmesa_buffer.resize(static_cast<size_t>(_video_width) *
                            static_cast<size_t>(_video_height) * 4);
      if (!osmesa().MakeCurrent(static_cast<OSMesaContext>(_osmesa_ctx),
                                _osmesa_buffer.data(), GL_UNSIGNED_BYTE,
                                _video_width, _video_height)) {
        _mgr->fatalError("MdlSimDriver", "OSMesaMakeCurrent failed");
      }
      _video_offscreen = true;
#endif
    }

    mjv_defaultCamera(&_cam);
    mjv_defaultOption(&_opt);
    mjv_defaultScene(&_scn);
    mjr_defaultContext(&_con);

    mjv_makeScene(_model, &_scn, 2000);
    mjr_makeContext(_model, &_con, mjFONTSCALE_150);
    if (_video_offscreen) {
      mjr_setBuffer(mjFB_OFFSCREEN, &_con);
      mjr_resizeOffscreen(_video_width, _video_height, &_con);
    }
    _render_initialized = true;

    if (_camera_preset && _data) {
      _cam.type = mjCAMERA_FREE;
      _cam.distance = 1.5;
      _cam.azimuth = 90.0;
      _cam.elevation = -10.0;
      _cam.lookat[0] = _data->qpos[0];
      _cam.lookat[1] = _data->qpos[1];
      _cam.lookat[2] = _data->qpos[2];
    } else {
      _cam.azimuth = 90;
      _cam.elevation = -20;
      _cam.distance = 2.0;
      _cam.lookat[0] = 0;
      _cam.lookat[1] = 0;
      _cam.lookat[2] = 0.2;
    }

    if (_camera_track) {
      _cam.type = mjCAMERA_FREE;
      if (_camera_track_body.empty()) {
        if (!_external_force_body.empty()) {
          _camera_track_body = _external_force_body;
        } else {
          _camera_track_body = "base_link_inertia";
        }
      }
      _camera_track_body_id = -2;
    }

    if (_window) {
      glfwSetWindowUserPointer(_window, this);
      glfwSetMouseButtonCallback(_window, _mouseButtonCallback);
      glfwSetCursorPosCallback(_window, _cursorPosCallback);
      glfwSetScrollCallback(_window, _scrollCallback);
      glfwSetKeyCallback(_window, _keyCallback);
      DBGPRINT("MdlSimDriver: Visualization window created successfully\n");
    } else {
      DBGPRINT("MdlSimDriver: Running in headless mode - no visualization window created\n");
    }
  } else {
    _window = nullptr;
  }

  if (_video_record) {
    _initVideo();
  }

  if (!_callback_registered) {
    if (mjcb_control != _controllerCallback_static) {
      // Register MuJoCo controller callback (global)
      mjcb_control = _controllerCallback_static;
    }
    g_cb_users.fetch_add(1, std::memory_order_relaxed);
    _callback_registered = true;
  }
}

int MdlSimDriver::_findJointBySuffix(const std::string& suffix) const {
  if (!_model) return -1;
  for (int j = 0; j < _model->njnt; ++j) {
    const char* name = mj_id2name(_model, mjOBJ_JOINT, j);
    if (!name) continue;
    const std::string joint_name(name);
    if (joint_name == suffix) return j;
    if (joint_name.size() >= suffix.size() &&
        joint_name.compare(joint_name.size() - suffix.size(), suffix.size(),
                           suffix) == 0) {
      return j;
    }
  }
  return -1;
}

int MdlSimDriver::_findActuatorForJoint(int joint_id) const {
  if (!_model || joint_id < 0) return -1;

  for (int a = 0; a < _model->nu; ++a) {
    if (_model->actuator_trnid[2 * a] == joint_id) {
      return a;
    }
  }

  const char* jname = mj_id2name(_model, mjOBJ_JOINT, joint_id);
  if (!jname) return -1;
  const std::string joint_name(jname);
  const auto slash = joint_name.find_last_of('/');
  const std::string suffix =
      (slash == std::string::npos) ? joint_name : joint_name.substr(slash + 1);

  for (int a = 0; a < _model->nu; ++a) {
    const char* aname = mj_id2name(_model, mjOBJ_ACTUATOR, a);
    if (!aname) continue;
    const std::string actuator_name(aname);
    if (actuator_name == suffix) return a;
    if (actuator_name.size() >= suffix.size() &&
        actuator_name.compare(actuator_name.size() - suffix.size(),
                              suffix.size(), suffix) == 0) {
      return a;
    }
  }

  return -1;
}

void MdlSimDriver::_buildAxisMapping() {
  if (!_model) return;

  for (int axis = 0; axis < kNumAxes; ++axis) {
    _axis_to_joint[axis] = -1;
    _axis_to_actuator[axis] = -1;
    _axis_qpos_adr[axis] = -1;
    _axis_dof_adr[axis] = -1;
  }
  for (int act = 0; act < kNumAxes; ++act) {
    _actuator_to_axis[act] = -1;
  }

  for (int axis = 0; axis < kNumAxes; ++axis) {
    const std::string suffix(kAxisJointSuffixes[axis]);
    const int joint_id = _findJointBySuffix(suffix);
    if (joint_id < 0) {
      _mgr->fatalError("MdlSimDriver",
                       "Required joint '%s' not found for axis %d",
                       suffix.c_str(), axis);
    }

    const int actuator_id = _findActuatorForJoint(joint_id);
    if (actuator_id < 0) {
      _mgr->fatalError("MdlSimDriver",
                       "No actuator drives required joint '%s' (axis %d)",
                       suffix.c_str(), axis);
    }
    if (actuator_id >= kNumAxes) {
      _mgr->fatalError("MdlSimDriver",
                       "Actuator index %d for joint '%s' exceeds %d-axis "
                       "controller assumption",
                       actuator_id, suffix.c_str(), kNumAxes);
    }
    if (_actuator_to_axis[actuator_id] != -1) {
      _mgr->fatalError(
          "MdlSimDriver",
          "Actuator %d mapped to multiple axes (%d and %d).",
          actuator_id, _actuator_to_axis[actuator_id], axis);
    }

    _axis_to_joint[axis] = joint_id;
    _axis_to_actuator[axis] = actuator_id;
    _axis_qpos_adr[axis] = _model->jnt_qposadr[joint_id];
    _axis_dof_adr[axis] = _model->jnt_dofadr[joint_id];
    _actuator_to_axis[actuator_id] = axis;
  }

  _joint_mapping_valid = true;
}

void MdlSimDriver::_destroySimulation() {
  DBGPRINT("MdlSimDriver::_destroySimulation\n");
  if (_callback_registered) {
    if (g_cb_users.fetch_sub(1, std::memory_order_relaxed) == 1) {
      if (mjcb_control == _controllerCallback_static) {
        mjcb_control = nullptr;
      }
    }
    _callback_registered = false;
  }

  // Clean up MuJoCo data and model objects
  if (_data) {
    mj_deleteData(_data);
    _data = nullptr;
  }

  if (_model) {
    mj_deleteModel(_model);
    _model = nullptr;
  }
  _knee_body_ids.fill(-1);
  _terrain_hfield = _terrain_geom = -1;

  _closeVideo();
  if (_render_initialized) {
    mjr_freeContext(&_con);
    mjv_freeScene(&_scn);
    _render_initialized = false;
  }
  if (_window) {
    glfwDestroyWindow(_window);
    _window = nullptr;
  }
  if (_glfw_initialized) {
    glfwTerminate();
    _glfw_initialized = false;
  }
#ifdef MDL_SIM_OSMESA
  if (_osmesa_ctx) {
    osmesa().DestroyContext(static_cast<OSMesaContext>(_osmesa_ctx));
    _osmesa_ctx = nullptr;
  }
#endif
}

void MdlSimDriver::_integrate(double dt) {
  // Forward integrate simulation for dt seconds (in simulation time)
  if (_model && _data) {
    CallbackDriverGuard guard(this);
    // Apply gravity setting before integration
    if (_gravityFlag) {
      // Use configured gravity values from TOML
      _model->opt.gravity[0] = _configured_gravity[0];
      _model->opt.gravity[1] = _configured_gravity[1];
      _model->opt.gravity[2] = _configured_gravity[2];
    } else {
      // Disable gravity by setting all components to zero
      _model->opt.gravity[0] = 0.0;
      _model->opt.gravity[1] = 0.0;
      _model->opt.gravity[2] = 0.0;
    }

    // Calculate how many simulation steps we need to advance by dt
    double current_time = _data->time;
    double target_time = current_time + dt;

    // Step the simulation until we reach the target time
    while (_data->time < target_time) {
      // Check if we need a smaller timestep for the final step
      double remaining_time = target_time - _data->time;
      if (remaining_time < _model->opt.timestep) {
        // Save original timestep
        double original_timestep = _model->opt.timestep;
        // Set smaller timestep for final step
        _model->opt.timestep = remaining_time;
        // DBGPRINT("MdlSimDriver: Adjusting timestep to %.3f seconds for final step\n",
        // remaining_time);
        mj_step(_model, _data);
        // Restore original timestep
        _model->opt.timestep = original_timestep;
        break;
      } else {
        // DBGPRINT("MdlSimDriver: Stepping simulation by %.3f seconds\n",
        // _model->opt.timestep);
        mj_step(_model, _data);
      }
    }
  }
}

void MdlSimDriver::_controllerCallback_static(const mjModel* m, mjData* d) {
  if (!g_tls_driver) {
    return;
  }
  if (g_tls_driver->model() != m) {
    return;
  }
  g_tls_driver->_controllerCallback(m, d);
}

// MuJoCo controller callback implementation
void MdlSimDriver::_controllerCallback(const mjModel* m, mjData* d) {
  // This callback is called by MuJoCo during each simulation step
  // before the physics integration, allowing us to compute control inputs

  if (!m || !d) return;

  _updateExternalForce(m, d);

  for (int a = 0; a < m->nu; ++a) {
    d->ctrl[a] = 0.0;
  }

  // Compute control torques using PD control in controller-axis convention.
  if (_joint_mapping_valid) {
    for (int axis = 0; axis < kNumAxes; ++axis) {
      const int actuator = _axis_to_actuator[axis];
      if (actuator < 0 || actuator >= m->nu) continue;

      if (!_enabled[axis]) continue;

      if (_cmd[axis].kp <= 0) _cmd[axis].kp = 0.0;
      if (_cmd[axis].kd <= 0) _cmd[axis].kd = 5.0;

      const double current_pos = d->actuator_length[actuator];
      const double current_vel = d->actuator_velocity[actuator];
      const double pos_error = current_pos - _cmd[axis].pos;
      const double vel_error = current_vel - _cmd[axis].vel;
      _tau[axis] =
          -_cmd[axis].kp * pos_error - _cmd[axis].kd * vel_error + _cmd[axis].tau;

      // Sanitize before writing to MuJoCo ctrl: a non-finite torque (e.g. from a
      // degenerate WBIC/QP solve under tight torque limits during RL
      // exploration) corrupts the simulator state and can crash the process.
      // MuJoCo already clamps finite values to the actuator forcerange, so only
      // NaN/Inf needs guarding — substitute zero torque for that step.
      d->ctrl[actuator] = std::isfinite(_tau[axis]) ? _tau[axis] : 0.0;
    }
    return;
  }

  for (int axis = 0; axis < m->nu && axis < kNumAxes; ++axis) {
    if (!_enabled[axis]) continue;

    if (_cmd[axis].kp <= 0) _cmd[axis].kp = 0.0;
    if (_cmd[axis].kd <= 0) _cmd[axis].kd = 5.0;
    const double current_pos = d->actuator_length[axis];
    const double current_vel = d->actuator_velocity[axis];
    const double pos_error = current_pos - _cmd[axis].pos;
    const double vel_error = current_vel - _cmd[axis].vel;
    _tau[axis] =
        -_cmd[axis].kp * pos_error - _cmd[axis].kd * vel_error + _cmd[axis].tau;
    // See NaN-sanitizing note above: never write non-finite ctrl to MuJoCo.
    d->ctrl[axis] = std::isfinite(_tau[axis]) ? _tau[axis] : 0.0;
  }
}

void MdlSimDriver::_readJointStates() {
  if (!_model || !_data) return;

  if (_joint_mapping_valid) {
    for (int axis = 0; axis < kNumAxes; ++axis) {
      const int actuator = _axis_to_actuator[axis];
      const int qpos_adr = _axis_qpos_adr[axis];
      const int dof_adr = _axis_dof_adr[axis];

      const double raw_act_pos =
          (actuator >= 0 && actuator < _model->nu)
              ? _data->actuator_length[actuator]
              : 0.0;
      const double raw_act_vel =
          (actuator >= 0 && actuator < _model->nu)
              ? _data->actuator_velocity[actuator]
              : 0.0;
      const double raw_act_tau =
          (actuator >= 0 && actuator < _model->nu)
              ? _data->actuator_force[actuator]
              : 0.0;
      const double raw_joint_pos =
          (qpos_adr >= 0 && qpos_adr < _model->nq) ? _data->qpos[qpos_adr] : 0.0;
      const double raw_joint_vel =
          (dof_adr >= 0 && dof_adr < _model->nv) ? _data->qvel[dof_adr] : 0.0;

      _state[axis].t = _now;
      _state[axis].pos = raw_act_pos + _sensorNoise(_joint_position_noise);
      _state[axis].vel = raw_act_vel + _sensorNoise(_joint_velocity_noise);
      _state[axis].tau = raw_act_tau;

      _log_joint_pos_mapped[axis] = static_cast<float>(_state[axis].pos);
      _log_joint_vel_mapped[axis] = static_cast<float>(_state[axis].vel);
      _log_joint_tau_mapped[axis] = static_cast<float>(_state[axis].tau);
      _log_joint_pos_raw_act[axis] = static_cast<float>(raw_act_pos);
      _log_joint_vel_raw_act[axis] = static_cast<float>(raw_act_vel);
      _log_joint_tau_raw_act[axis] = static_cast<float>(raw_act_tau);
      _log_joint_pos_raw_joint[axis] = static_cast<float>(raw_joint_pos);
      _log_joint_vel_raw_joint[axis] = static_cast<float>(raw_joint_vel);
    }
    return;
  }

  for (int axis = 0; axis < _model->nu && axis < kNumAxes; ++axis) {
    _state[axis].t = _now;
    _state[axis].pos = _data->actuator_length[axis] +
                       _sensorNoise(_joint_position_noise);
    _state[axis].vel = _data->actuator_velocity[axis] +
                       _sensorNoise(_joint_velocity_noise);
    _state[axis].tau = _data->actuator_force[axis];

    _log_joint_pos_mapped[axis] = static_cast<float>(_state[axis].pos);
    _log_joint_vel_mapped[axis] = static_cast<float>(_state[axis].vel);
    _log_joint_tau_mapped[axis] = static_cast<float>(_state[axis].tau);
    _log_joint_pos_raw_act[axis] =
        static_cast<float>(_data->actuator_length[axis]);
    _log_joint_vel_raw_act[axis] =
        static_cast<float>(_data->actuator_velocity[axis]);
    _log_joint_tau_raw_act[axis] =
        static_cast<float>(_data->actuator_force[axis]);
    _log_joint_pos_raw_joint[axis] = 0.f;
    _log_joint_vel_raw_joint[axis] = 0.f;
  }
}

void MdlSimDriver::_readIMUData() {
  if (_model && _data) {
    using quaternion::Quaternion;
    // Get orientation quaternion (qpos[3:7])
    Quaternion<double> q(_data->qpos[3], _data->qpos[4], _data->qpos[5], _data->qpos[6]);
    for (int i = 0; i < 4; ++i) _imu.q.v[i] = q.to_array()[i];
    // RPY (roll, pitch, yaw)
    auto q_unit = quaternion::normalize(q);
    double rpy_zyx[3];
    quatToRPYZYX(q_unit, rpy_zyx);
    _imu.rpy[0] = rpy_zyx[0];  // roll
    _imu.rpy[1] = rpy_zyx[1];  // pitch
    _imu.rpy[2] = rpy_zyx[2];  // yaw
    // Linear acceleration: prefer MuJoCo sensor reading when available.
    int acc_id = mj_name2id(_model, mjOBJ_SENSOR, "acc");
    if (acc_id >= 0 && _model->sensor_dim[acc_id] >= 3) {
      const mjtNum* acc = _data->sensordata + _model->sensor_adr[acc_id];
      _imu.acc.v[0] = static_cast<double>(acc[0]);
      _imu.acc.v[1] = static_cast<double>(acc[1]);
      _imu.acc.v[2] = static_cast<double>(acc[2]);
    } else {
      DBGPRINT("MdlSimDriver: Warning - IMU accelerometer sensor 'acc' not found, using fallback calculation\n");

      // Fallback: subtract gravity, then rotate to body frame.
      double acc_world[3] = {_data->qacc[0] - _model->opt.gravity[0],
                             _data->qacc[1] - _model->opt.gravity[1],
                             _data->qacc[2] - _model->opt.gravity[2]};
      Quaternion<double> acc_q(0, acc_world[0], acc_world[1], acc_world[2]);
      Quaternion<double> acc_body_q = quaternion::conj(q_unit) * acc_q * q_unit;
      _imu.acc.v[0] = acc_body_q.b();
      _imu.acc.v[1] = acc_body_q.c();
      _imu.acc.v[2] = acc_body_q.d();
    }
    // Angular velocity: MuJoCo qvel[3:6] is already in body frame
    if (_model->nq >= 6) {
      _imu.gyro.v[0] = _data->qvel[3];
      _imu.gyro.v[1] = _data->qvel[4];
      _imu.gyro.v[2] = _data->qvel[5];
    } else {
      _imu.gyro.v[0] = _imu.gyro.v[1] = _imu.gyro.v[2] = 0.0;
    }
    // Magnetometer: world north (1,0,0) rotated to body frame
    Quaternion<double> mag_q(0, 1.0, 0.0, 0.0);
    Quaternion<double> mag_body_q = quaternion::conj(q_unit) * mag_q * q_unit;
    _imu.mag.v[0] = mag_body_q.b();
    _imu.mag.v[1] = mag_body_q.c();
    _imu.mag.v[2] = mag_body_q.d();
    _imu.t = _now;
    if (_sensor_noise_enable) {
      for (int i = 0; i < 3; ++i) {
        _imu.rpy[i] += _sensorNoise(_imu_orientation_noise);
        _imu.gyro.v[i] += _sensorNoise(_imu_gyro_noise);
        _imu.acc.v[i] += _sensorNoise(_imu_accel_noise);
      }
      const double cr = std::cos(0.5 * _imu.rpy[0]);
      const double sr = std::sin(0.5 * _imu.rpy[0]);
      const double cp = std::cos(0.5 * _imu.rpy[1]);
      const double sp = std::sin(0.5 * _imu.rpy[1]);
      const double cy = std::cos(0.5 * _imu.rpy[2]);
      const double sy = std::sin(0.5 * _imu.rpy[2]);
      _imu.q.v[0] = cr * cp * cy + sr * sp * sy;
      _imu.q.v[1] = sr * cp * cy - cr * sp * sy;
      _imu.q.v[2] = cr * sp * cy + sr * cp * sy;
      _imu.q.v[3] = cr * cp * sy - sr * sp * cy;
    }
  }
}

double MdlSimDriver::_sensorNoise(double half_width) {
  if (!_sensor_noise_enable || !(half_width > 0.0)) return 0.0;
  return std::uniform_real_distribution<double>(-half_width, half_width)(
      _sensor_noise_rng);
}

void MdlSimDriver::_reseedSensorNoise() {
  std::seed_seq seq{_sensor_noise_seed, _run_seed,
                    static_cast<unsigned int>(_env_id)};
  _sensor_noise_rng.seed(seq);
}

void MdlSimDriver::_updateForceCurriculum(mjtNum now) {
  // Adaptive difficulty on the disturbance magnitude, in the training
  // distribution only -- reward, survival band and the evaluation are all
  // untouched.
  //
  // Uniform sampling over the full range leaves the policy stuck: pushes below
  // its tolerance teach nothing and pushes above it end the episode in ~0.2 s,
  // so it never experiences resisting a push AND surviving, which is the
  // trajectory the reward would pay for. Measured survival sat in (16, 22] N*s
  // from 5 M through 12 M steps without moving. Scaling toward whatever
  // magnitude the robot survives ~60% of the time keeps every pulse near the
  // boundary, where the outcome still depends on what the policy does.
  //
  // kUp/kDown set that equilibrium: the scale is stationary when
  // p*log(kUp) + (1-p)*log(kDown) = 0, i.e. p ~ 0.6.
  if (!_curriculum_enable || !_curriculum_pending || !_data) {
    return;
  }
  if (_data->qpos == nullptr || _model == nullptr || _model->nq < 7) {
    return;
  }
  constexpr mjtNum kUp = 1.02;
  constexpr mjtNum kDown = 0.97;

  const mjtNum z = _data->qpos[2];
  const bool fell = (z < _curriculum_z_min || z > _curriculum_z_max);
  if (fell) {
    // Failed before the verdict was due: the pulse was too strong to answer.
    _curriculum_scale *= kDown;
    _curriculum_pending = false;
  } else if (now >= _curriculum_verdict_time) {
    _curriculum_scale *= kUp;
    _curriculum_pending = false;
  } else {
    return;  // still inside the settling window
  }
  _curriculum_scale =
      std::clamp(_curriculum_scale, _curriculum_scale_min, mjtNum(1.0));
  _log_curriculum_scale = static_cast<float>(_curriculum_scale);
}

bool MdlSimDriver::getSimBaseState(SimBaseState& out) const {
  if (!_model || !_data) return false;
  if (_model->nq < 7 || _model->nv < 6) return false;

  out.time = _data->time;
  out.position[0] = _data->qpos[0];
  out.position[1] = _data->qpos[1];
  out.position[2] = _data->qpos[2];
  out.orientation[0] = _data->qpos[3];
  out.orientation[1] = _data->qpos[4];
  out.orientation[2] = _data->qpos[5];
  out.orientation[3] = _data->qpos[6];
  out.v_world[0] = _data->qvel[0];
  out.v_world[1] = _data->qvel[1];
  out.v_world[2] = _data->qvel[2];
  out.omega_body[0] = _data->qvel[3];
  out.omega_body[1] = _data->qvel[4];
  out.omega_body[2] = _data->qvel[5];
  return true;
}

void MdlSimDriver::_queueSphere(const mjtNum pos[3], mjtNum radius,
                                const float rgba[4]) {
  if (radius <= 0.0) return;
  if (!pos || !rgba) return;
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(pos[i])) {
      return;
    }
  }
  PendingSphere sphere;
  sphere.radius = radius;
  for (int i = 0; i < 3; ++i) {
    sphere.pos[i] = pos[i];
  }
  for (int i = 0; i < 4; ++i) {
    sphere.rgba[i] = rgba[i];
  }
  _viz_spheres.push_back(sphere);
}

void MdlSimDriver::_queueArrow(const mjtNum pos[3], const mjtNum dir[3],
                               mjtNum length, mjtNum radius,
                               const float rgba[4]) {
  if (!pos || !dir || !rgba) return;
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(pos[i]) || !std::isfinite(dir[i])) {
      return;
    }
  }

  const mjtNum n =
      std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
  if (n <= 1e-9) return;

  mjtNum final_len = length;
  if (!(final_len > 1e-9)) {
    final_len = std::max<mjtNum>(1e-4, n * _viz_force_scale);
  }

  mjtNum final_rad = radius;
  if (!(final_rad > 1e-9)) {
    final_rad = std::max<mjtNum>(1e-4, final_len * 0.06);
  }

  mjtNum head_rad = std::max<mjtNum>(final_rad * 1.6, final_len * 0.04);

  PendingArrow arrow;
  for (int i = 0; i < 3; ++i) {
    arrow.pos[i] = pos[i];
    arrow.dir[i] = dir[i];
  }
  arrow.length = final_len;
  arrow.radius = final_rad;
  arrow.head_radius = head_rad;
  for (int i = 0; i < 4; ++i) {
    arrow.rgba[i] = rgba[i];
  }
  _viz_arrows.push_back(arrow);
}

void MdlSimDriver::_appendVisualization() {
  if (_viz_spheres.empty() && _viz_arrows.empty()) return;

  for (const auto& sphere : _viz_spheres) {
    if (_scn.ngeom >= _scn.maxgeom) break;
    mjvGeom* geom = _scn.geoms + _scn.ngeom++;
    mjtNum size[3] = {sphere.radius, sphere.radius, sphere.radius};
    mjv_initGeom(geom, mjGEOM_SPHERE, size, sphere.pos, nullptr,
                 sphere.rgba);
    geom->emission = 0.8f;
  }

  for (const auto& arrow : _viz_arrows) {
    if (_scn.ngeom >= _scn.maxgeom) break;

    const mjtNum n =
        std::sqrt(arrow.dir[0] * arrow.dir[0] + arrow.dir[1] * arrow.dir[1] +
                  arrow.dir[2] * arrow.dir[2]);
    mjtNum dir_unit[3] = {1.0, 0.0, 0.0};
    if (n > 1e-9) {
      dir_unit[0] = arrow.dir[0] / n;
      dir_unit[1] = arrow.dir[1] / n;
      dir_unit[2] = arrow.dir[2] / n;
    }

    mjtNum tail[3] = {arrow.pos[0], arrow.pos[1], arrow.pos[2]};
    mjtNum tip[3] = {tail[0] + arrow.length * dir_unit[0],
                     tail[1] + arrow.length * dir_unit[1],
                     tail[2] + arrow.length * dir_unit[2]};

    mjvGeom* geom = _scn.geoms + _scn.ngeom++;
    mjtNum size[3] = {arrow.radius, arrow.head_radius, arrow.length};
    mjv_initGeom(geom, mjGEOM_ARROW, size, tail, nullptr, arrow.rgba);
    mjv_connector(geom, mjGEOM_ARROW, arrow.radius, tail, tip);
    geom->size[0] = arrow.radius;
    geom->size[1] = arrow.head_radius;
    geom->size[2] = arrow.length;
    geom->emission = 0.8f;
  }

  _viz_spheres.clear();
  _viz_arrows.clear();
}

int MdlSimDriver::_resolveExternalForceBodyId() const {
  if (!_model) return -1;

  auto try_body = [&](const std::string& name) -> int {
    if (name.empty()) return -1;
    return mj_name2id(_model, mjOBJ_BODY, name.c_str());
  };

  int id = try_body(_external_force_body);
  if (id >= 0) return id;

  if (_external_force_body.find('/') == std::string::npos) {
    id = try_body("go2/" + _external_force_body);
    if (id >= 0) return id;
  }

  id = try_body("go2/base_link_inertia");
  if (id >= 0) return id;

  id = try_body("base_link_inertia");
  if (id >= 0) return id;

  id = try_body("body_frame");
  if (id >= 0) return id;

  return -1;
}

void MdlSimDriver::_sampleExternalForceOnset() {
  _external_force_direction = -1;
  _external_force_requested_impulse = 0.0;
  if (_external_force_onset_phase < 0.0) {
    std::uniform_real_distribution<mjtNum> phase_dist(0.0, 1.0);
    _external_force_onset_phase_target = phase_dist(_external_force_rng);
  } else {
    _external_force_onset_phase_target = _external_force_onset_phase;
  }
  _external_force_onset_latched = false;
  _external_force_cycles_elapsed = 0;
  _external_force_have_prev_gait_phase = false;
  _external_force_prev_gait_phase = 0.f;
  _external_force_onset_time = 0.0;
  _log_external_force_onset_time = 0.f;
  _log_external_force_onset_phase =
      static_cast<float>(_external_force_onset_phase_target);
}

void MdlSimDriver::invalidateModuleCache() {
  // Cleared, not re-resolved: update() re-resolves each of these the next time
  // it runs, by which point the replacement modules have been registered.
  _gait_scheduler = nullptr;
  _convex_mpc = nullptr;
}

float MdlSimDriver::_gaitPhase() const {
  // Full-cycle gait phase in [0,1). Only one of the two gait modules is ever
  // running (the supervisor grabs MdlCtGaitScheduler for RL locomotion and
  // MdlConvexMPC for WBIC), so take whichever is live. Both report the same
  // quantity -- the scheduler's theta and OffsetDurationGait::_phase -- so the
  // two controllers are pushed over the same phase distribution.
  if (_gait_scheduler != nullptr && _gait_scheduler->hasSchedule()) {
    return _gait_scheduler->gaitSchedule().gait_phase;
  }
  if (_convex_mpc != nullptr && _convex_mpc->hasOutput()) {
    // output().contact_state is the hard 0/1 flag WBIC consumes; the gait's own
    // full-cycle phase is what places the onset.
    return _convex_mpc->gaitPhase();
  }
  if (_data && _external_force_fallback_phase_period > 0.0) {
    // The end-to-end policy has no scheduler by design. This clock exists only
    // to place evaluation/training impulses over a repeatable phase-like
    // interval; it is not exposed to or consumed by the controller.
    return static_cast<float>(
        std::fmod(_data->time, _external_force_fallback_phase_period) /
        _external_force_fallback_phase_period);
  }
  return -1.0f;
}

void MdlSimDriver::_updateExternalForceOnsetLatch(const mjData* d) {
  const float phase = _gaitPhase();
  if (phase < 0.0f) return;
  const float prev = _external_force_prev_gait_phase;
  const bool had_prev = _external_force_have_prev_gait_phase;
  _external_force_prev_gait_phase = phase;
  _external_force_have_prev_gait_phase = true;
  if (!had_prev) return;

  const bool wrapped = phase < prev;
  if (wrapped) ++_external_force_cycles_elapsed;
  if (_external_force_cycles_elapsed < _external_force_onset_cycle) return;

  const float target = static_cast<float>(_external_force_onset_phase_target);
  const bool crossed = wrapped ? (target > prev || target <= phase)
                               : (target > prev && target <= phase);
  if (!crossed) return;

  _external_force_onset_latched = true;
  _external_force_onset_time = d->time;
  _log_external_force_onset_time = static_cast<float>(d->time);
}

void MdlSimDriver::_advanceExternalForceRamp(rtcore::CLOCK dt_us) {
  if (!_external_force_ramp_enable) return;
  // Counted once per control tick, not in the MuJoCo callback, which runs a
  // varying number of times per tick. Deliberately NOT reset between episodes:
  // it measures progress through training, not through an episode. Past the
  // total, the last level holds.
  _external_force_ramp_us += dt_us;
  const double progress = static_cast<double>(_external_force_ramp_us) /
                          static_cast<double>(_external_force_ramp_total_us);
  const int levels = static_cast<int>(_external_force_ramp_fractions.size());
  while (_external_force_ramp_level < levels &&
         progress >= _external_force_ramp_fractions[_external_force_ramp_level]) {
    ++_external_force_ramp_level;
  }
}

double MdlSimDriver::_activeCardinalCeiling(int direction) const {
  // Without a ramp the per-direction ceilings are the config's, unchanged --
  // every pre-ramp config keeps its exact behaviour.
  if (!_external_force_ramp_enable) {
    return _external_force_impulses[direction];
  }
  // One ceiling for all six directions: the ramp exists to state a schedule in
  // one line ("1 -> 2 -> 3 m/s"), and per-direction ceilings are what made the
  // v4 card_a/card_b stages impossible to justify in a paper.
  return _external_force_ramp_ceilings[_external_force_ramp_level];
}

void MdlSimDriver::_updateExternalForce(const mjModel* m, mjData* d) {
  for (int i = 0; i < 3; ++i) {
    _external_force_applied_world[i] = 0.0;
    _log_external_force_applied_world[i] = 0.f;
  }

  if (!m || !d) return;
  if (_external_force_body_id < 0 ||
      _external_force_body_id >= m->nbody) {
    return;
  }

  mjtNum* xfrc = d->xfrc_applied + 6 * _external_force_body_id;
  for (int i = 0; i < 6; ++i) {
    xfrc[i] = 0.0;
  }

  // Latch the onset even when no force is configured: the evaluation harness
  // windows its metrics on onset_time, so a no-force control cell must be
  // scored over the same window as the cells it is compared against.
  if (!_external_force_onset_latched) {
    _updateExternalForceOnsetLatch(d);
  }

  if (!_external_force_enable) return;
  if (_external_force_mode != "fixed" && _external_force_mode != "random") {
    return;
  }
  if (!_external_force_onset_latched) {
    for (int i = 0; i < 3; ++i) {
      _external_force_current[i] = 0.0;
    }
    return;
  }

  if (_external_force_mode == "fixed") {
    // Square-wave pulsing: after onset, apply the force for _on_duration s, then
    // remove it for _off_duration s, and repeat. _off_duration <= 0 keeps the
    // force constantly on (legacy behaviour used by the eval sweep).
    bool force_on = true;
    if (_external_force_on_duration > 0.0 &&
        _external_force_off_duration > 0.0) {
      const mjtNum period =
          _external_force_on_duration + _external_force_off_duration;
      const mjtNum phase =
          std::fmod(d->time - _external_force_onset_time, period);
      force_on = phase < _external_force_on_duration;
    }
    for (int i = 0; i < 3; ++i) {
      _external_force_current[i] = force_on ? _external_force[i] : 0.0;
    }
  } else {
    // Random mode. With both durations set this is a train of random impulses:
    // a fresh force is drawn at the start of each ON window, held for
    // on_duration, then released for off_duration.
    //
    // The legacy branch below instead resamples every interval and never
    // releases, so the robot is shaken by a zero-mean process that is
    // re-randomised faster than it can respond. That rewards damping noise,
    // while the evaluation applies one isolated pulse and rewards a fast, large
    // impulse response -- opposite behaviours. Leaving the durations unset
    // keeps the legacy path so existing configs are unaffected.
    if (_external_force_on_duration > 0.0 &&
        _external_force_off_duration > 0.0) {
      const mjtNum period =
          _external_force_on_duration + _external_force_off_duration;
      const mjtNum elapsed = d->time - _external_force_onset_time;
      const mjtNum phase = std::fmod(elapsed, period);
      const long window = static_cast<long>(elapsed / period);
      _updateForceCurriculum(d->time);
      if (phase < _external_force_on_duration) {
        // Draw once per window, not once per tick, so the force is held.
        if (window != _external_force_window_index) {
          // The scale is a CURRICULUM output, so it only applies when the
          // curriculum is running. Without this guard, turning the curriculum
          // off froze the scale at external_force_curriculum_start and silently
          // attenuated every disturbance -- Beta1 read [40, 40, 70] in its
          // config and trained against [12, 12, 21].
          // See docs/force_curriculum_scale_bug.md.
          const mjtNum scale = _curriculum_enable ? _curriculum_scale : 1.0;
          if (_external_force_cardinal) {
            std::fill_n(_external_force_current, 3, 0.0);
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            _external_force_direction = -1;
            _external_force_requested_impulse = 0.0;
            if (unit(_external_force_rng) >= _external_force_noforce_probability) {
              std::uniform_int_distribution<int> direction(0, 5);
              _external_force_direction = direction(_external_force_rng);
              // 75% near the current ceiling, 25% easier examples. Each
              // signed direction has its own ceiling, updated between blocks.
              const double fraction = unit(_external_force_rng) < 0.75
                  ? 0.5 + 0.5 * unit(_external_force_rng)
                  : 0.5 * unit(_external_force_rng);
              _external_force_requested_impulse =
                  fraction * _activeCardinalCeiling(_external_force_direction);
              const int axis = _external_force_direction / 2;
              const double sign = _external_force_direction % 2 == 0 ? 1.0 : -1.0;
              // For "velocity" the requested magnitude IS the kick in m/s;
              // only a force is spread over the ON window.
              const double denom = (_external_force_type == "velocity")
                                       ? 1.0
                                       : _external_force_on_duration;
              _external_force_current[axis] =
                  sign * _external_force_requested_impulse / denom;
            }
            // Each cardinal pulse uses its own onset orientation.
            _external_force_frame_latched = false;
          } else {
            for (int i = 0; i < 3; ++i) {
              mjtNum max_abs = std::abs(_external_force_max[i]) * scale;
              std::uniform_real_distribution<mjtNum> dist(-max_abs, max_abs);
              _external_force_current[i] = dist(_external_force_rng);
            }
          }
          _external_force_window_index = window;
          if (_curriculum_enable) {
            // Judge this pulse once it has passed plus a settling margin.
            _curriculum_verdict_time =
                d->time + _external_force_on_duration + kCurriculumSettle;
            _curriculum_pending = true;
          }
        }
      } else {
        for (int i = 0; i < 3; ++i) {
          _external_force_current[i] = 0.0;
        }
      }
    } else if (d->time >= _external_force_next_time) {
      for (int i = 0; i < 3; ++i) {
        mjtNum max_abs = std::abs(_external_force_max[i]);
        std::uniform_real_distribution<mjtNum> dist(-max_abs, max_abs);
        _external_force_current[i] = dist(_external_force_rng);
      }
      _external_force_next_time = d->time + _external_force_interval;
    }
  }

  if (_external_force_frame == "world") {
    for (int i = 0; i < 3; ++i) {
      _external_force_applied_world[i] = _external_force_current[i];
    }
  } else {
    const mjtNum* body_xmat = d->xmat + 9 * _external_force_body_id;
    const bool force_nonzero =
        _external_force_current[0] != 0.0 ||
        _external_force_current[1] != 0.0 ||
        _external_force_current[2] != 0.0;
    if (_external_force_frame == "body_latched_at_onset" &&
        !_external_force_frame_latched && force_nonzero) {
      for (int i = 0; i < 9; ++i) {
        _external_force_latched_xmat[i] = body_xmat[i];
      }
      _external_force_frame_latched = true;
    }

    const mjtNum* force_xmat =
        (_external_force_frame == "body_latched_at_onset" &&
         _external_force_frame_latched)
            ? _external_force_latched_xmat
            : body_xmat;
      mju_mulMatVec(_external_force_applied_world, force_xmat,
                    _external_force_current, 3, 3);
  }

  for (int i = 0; i < 3; ++i) {
    _log_external_force_applied_world[i] =
        static_cast<float>(_external_force_applied_world[i]);
  }

  if (_external_force_type == "velocity") {
    // One instantaneous kick per ON window. xfrc stays zero: the disturbance
    // is delivered entirely through the base velocity, as legged_gym does.
    long window = 0;
    bool window_on = true;
    if (_external_force_on_duration > 0.0 &&
        _external_force_off_duration > 0.0) {
      const mjtNum period =
          _external_force_on_duration + _external_force_off_duration;
      const mjtNum elapsed = d->time - _external_force_onset_time;
      window = static_cast<long>(elapsed / period);
      window_on = std::fmod(elapsed, period) < _external_force_on_duration;
    }
    // All THREE components are applied. legged_gym's `_push_robots` is x/y
    // only, and training configs accordingly set z = 0, but the evaluation
    // protocol sweeps six directions including up/down. Dropping z here would
    // make those two cells apply nothing at all and score as total survival.
    const bool nonzero = _external_force_applied_world[0] != 0.0 ||
                         _external_force_applied_world[1] != 0.0 ||
                         _external_force_applied_world[2] != 0.0;
    if (window_on && nonzero && window != _external_push_last_window) {
      const bool add = (_external_push_semantics == "add");
      for (int i = 0; i < 3; ++i) {
        const double dv = _external_force_applied_world[i];
        d->qvel[i] = add ? d->qvel[i] + dv : dv;
      }
      _external_push_last_window = window;
    }
    return;
  }

  for (int i = 0; i < 3; ++i) {
    xfrc[i] = _external_force_applied_world[i];
  }
}

rtcore::CLOCK MdlSimDriver::simStepPeriod() const {
  if (!_model) return 0;
  return static_cast<rtcore::CLOCK>(_model->opt.timestep * 1e6);
}

void MdlSimDriver::resetSimulation() {
  if (!_model || !_data) return;
  // Runtime may recreate pipeline modules on episode reset; invalidate cached
  // module pointers to avoid use-after-free in visualization paths.
  _viz_state_estimator = nullptr;
  _viz_leg_controller = nullptr;
  _viz_quadruped = nullptr;
  _viz_model.reset();

  mj_resetData(_model, _data);
  if (static_cast<int>(_reset_qpos.size()) == _model->nq) {
    std::copy(_reset_qpos.begin(), _reset_qpos.end(), _data->qpos);
    // Spawn at a varying stance height so the policy has to drive z back to the
    // reference rather than memorise one starting posture. Shares the external
    // force RNG: both are per-episode reset draws off the same seed.
    if (_initial_height_noise > 0.0 && _model->nq > 2) {
      std::uniform_real_distribution<mjtNum> height_dist(
          -_initial_height_noise, _initial_height_noise);
      _data->qpos[2] += height_dist(_external_force_rng);
    }
  }
  if (static_cast<int>(_reset_qvel.size()) == _model->nv) {
    std::copy(_reset_qvel.begin(), _reset_qvel.end(), _data->qvel);
  }
  if (_terrain_hfield >= 0) {
    // A new ground every episode, level around the spawn point.
    quadruped::FillRoughTerrain(_model, _terrain_hfield, _terrain_geom,
                                _terrain_height, _data->qpos[0], _data->qpos[1],
                                _terrain_rng);
    if (_render_initialized) mjr_uploadHField(_model, &_con, _terrain_hfield);
  }
  mj_forward(_model, _data);
  _sampleExternalForceOnset();
  _external_force_next_time =
      (_external_force_enable && _external_force_mode != "fixed")
          ? _external_force_onset_time
          : 0.0;
  for (int i = 0; i < 3; ++i) {
    _external_force_current[i] = 0.0;
    _external_force_applied_world[i] = 0.0;
    _log_external_force_applied_world[i] = 0.f;
  }
  _external_force_frame_latched = false;
  // Without this the next episode's first ON window can match the previous
  // episode's index and silently reuse its force instead of drawing a new one.
  _external_force_window_index = -1;
  // Same hazard for the velocity-kick path: a stale window index would swallow
  // the next episode's first kick entirely.
  _external_push_last_window = -1;
  // Drop any in-flight curriculum verdict: the pulse it referred to belongs to
  // the episode that just ended. _curriculum_scale deliberately carries over.
  _curriculum_pending = false;
  resetCommandState_();
  // Repopulate sensor/state caches from the reset MuJoCo state immediately so
  // the first post-reset logs/observations are not transient zeros.
  _now = _data->time * 1000000;
  _log_sim_time = static_cast<float>(_data->time);  // sim-clock axis for the logs
  _last_render_time = _now;
  _last_video_time = 0;
  _readJointStates();
  _readIMUData();
}

SimForceState MdlSimDriver::forceState() const {
  SimForceState out;
  out.time = _data ? _data->time : 0.0;
  out.onset = _external_force_onset_latched ? _external_force_onset_time : -1.0;
  out.phase = _external_force_onset_phase_target;
  out.direction = _external_force_direction;
  out.requested_impulse = _external_force_requested_impulse;
  out.ramp_level = _external_force_ramp_level;
  out.ramp_time = CLOCK_TO_SEC(_external_force_ramp_us);
  std::copy_n(_external_force_applied_world, 3, out.applied);
  return out;
}

namespace {
// The floating base is the body that owns the model's free joint.
int floatingBaseBody(const mjModel* m) {
  if (!m) return -1;
  for (int j = 0; j < m->njnt; ++j) {
    if (m->jnt_type[j] == mjJNT_FREE) return m->jnt_bodyid[j];
  }
  return -1;
}
}  // namespace

SimRobotState MdlSimDriver::robotState() const {
  SimRobotState out;
  if (!_model || !_data || _model->nq < 7 || _model->nv < 6) return out;
  for (int i = 0; i < 3; ++i) out.base_pos[i] = _data->qpos[i];
  for (int i = 0; i < 4; ++i) out.base_quat_wxyz[i] = _data->qpos[3 + i];
  for (int i = 0; i < 3; ++i) out.lin_vel_world[i] = _data->qvel[i];
  // MuJoCo stores a free joint's angular velocity in the body frame; Isaac
  // Gym's root state (and so legged_gym) holds it in the world frame.
  mjtNum omega_world[3];
  mju_rotVecQuat(omega_world, _data->qvel + 3, _data->qpos + 3);
  for (int i = 0; i < 3; ++i) out.ang_vel_world[i] = omega_world[i];
  if (_joint_mapping_valid) {
    for (int axis = 0; axis < kNumAxes; ++axis) {
      const int qadr = _axis_qpos_adr[axis];
      const int dadr = _axis_dof_adr[axis];
      const int act = _axis_to_actuator[axis];
      out.q[axis] = (qadr >= 0) ? _data->qpos[qadr] : 0.0;
      out.qd[axis] = (dadr >= 0) ? _data->qvel[dadr] : 0.0;
      out.tau[axis] = (act >= 0 && act < _model->nu) ? _data->actuator_force[act]
                                                      : 0.0;
    }
  }
  return out;
}

void MdlSimDriver::setRobotState(const SimRobotState& state) {
  if (!_model || !_data || _model->nq < 7 || _model->nv < 6) return;
  for (int i = 0; i < 3; ++i) _data->qpos[i] = state.base_pos[i];
  mjtNum quat[4];
  for (int i = 0; i < 4; ++i) quat[i] = state.base_quat_wxyz[i];
  mju_normalize4(quat);
  for (int i = 0; i < 4; ++i) _data->qpos[3 + i] = quat[i];
  for (int i = 0; i < 3; ++i) _data->qvel[i] = state.lin_vel_world[i];
  // World-frame angular velocity -> free-joint body frame.
  mjtNum quat_inv[4];
  mju_negQuat(quat_inv, quat);
  mjtNum omega_world[3] = {state.ang_vel_world[0], state.ang_vel_world[1],
                           state.ang_vel_world[2]};
  mju_rotVecQuat(_data->qvel + 3, omega_world, quat_inv);
  if (_joint_mapping_valid) {
    for (int axis = 0; axis < kNumAxes; ++axis) {
      if (_axis_qpos_adr[axis] >= 0) _data->qpos[_axis_qpos_adr[axis]] = state.q[axis];
      if (_axis_dof_adr[axis] >= 0) _data->qvel[_axis_dof_adr[axis]] = state.qd[axis];
    }
  }
  mju_zero(_data->qacc_warmstart, _model->nv);
  mj_forward(_model, _data);
  _readJointStates();
  _readIMUData();
}
// Training-time disturbance injection. legged_gym's `_push_robots` OVERWRITES
// base x/y velocity; this project adds a delta-v instead, so that the
// disturbance is the quantity applied rather than a value that depends on the
// robot's own speed. Deviation from unitree_rl_gym, deliberate and project-wide:
// evaluation sweeps delta-v, and training must not use a different notion of a
// push. Training only; `pd_push_robots` is off for evaluation, and it never
// reaches a policy observation.
void MdlSimDriver::addBaseLinearVelocityXY(double dvx, double dvy) {
  if (!_model || !_data || _model->nv < 6) return;
  _data->qvel[0] += dvx;
  _data->qvel[1] += dvy;
}

// Surface override. Two sanctioned callers only: legged_gym's training-time
// friction randomisation (`pd_randomize_friction`), and the `evaluation_friction`
// robustness cell, which applies one coefficient identically to every arm.
// The evaluation default (-1) leaves the MJCF's nominal friction untouched.
void MdlSimDriver::setFriction(double mu) {
  if (!_model || !std::isfinite(mu) || mu < 0.0) return;
  for (int g = 0; g < _model->ngeom; ++g) {
    _model->geom_friction[3 * g] = mu;
  }
}

void MdlSimDriver::setTerrainHeight(double height) {
  if (!std::isfinite(height) || height < 0.0) {
    throw std::invalid_argument("terrain height must be finite and >= 0");
  }
  if (height > 0.0 && _terrain_hfield < 0) {
    throw std::invalid_argument(
        "terrain height > 0 needs a model with a height field named 'terrain', "
        "such as models/go2/scene_rough.xml");
  }
  if (_model && _terrain_hfield >= 0) {
    const double base = _model->geom_pos[3 * _terrain_geom + 2];
    const double top = base + _model->hfield_size[4 * _terrain_hfield + 2];
    if (base > -0.5 * height || top < 0.5 * height) {
      throw std::invalid_argument(
          "terrain height exceeds the range of the 'terrain' height field");
    }
  }
  _terrain_height = height;
}

// The ground plane's sliding friction, read straight from the MJCF. This is
// the single source of truth for the ground coefficient: tasks that need it
// (legged_gym's PhysX-equivalent pair value, for one) derive it from the model
// instead of duplicating the number in a task constant.
double MdlSimDriver::groundFriction() const {
  if (!_model) return 0.0;
  for (int g = 0; g < _model->ngeom; ++g) {
    if (_model->geom_type[g] == mjGEOM_PLANE) return _model->geom_friction[3 * g];
  }
  return 0.0;
}

// setActuatorForceLimits was removed: the Go2 MJCF already declares
// forcerange [-23.7,23.7] / [-23.7,23.7] / [-45.43,45.43], so clamping the
// plant from code duplicated the model and risked silent divergence from it.
// test_parameter_parity.py::test_mjcf_forcerange_matches_go2 guards the XML.

double MdlSimDriver::baseContactForceNorm() const {
  if (!_model || !_data) return 0.0;
  const int base = floatingBaseBody(_model);
  if (base < 0) return 0.0;
  mjtNum net[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < _data->ncon; ++c) {
    const mjContact& contact = _data->contact[c];
    const bool on1 = contact.geom1 >= 0 && _model->geom_bodyid[contact.geom1] == base;
    const bool on2 = contact.geom2 >= 0 && _model->geom_bodyid[contact.geom2] == base;
    if (on1 == on2) continue;  // not touching the base, or base-base
    mjtNum local[6];
    mj_contactForce(_model, _data, c, local);
    // Contact frame rows are the axes (normal first). The returned wrench is
    // the one geom1 exerts on geom2, so flip it when the base is geom1.
    const mjtNum sign = on2 ? 1.0 : -1.0;
    for (int i = 0; i < 3; ++i) {
      net[i] += sign * (contact.frame[i] * local[0] + contact.frame[3 + i] * local[1] +
                        contact.frame[6 + i] * local[2]);
    }
  }
  return std::sqrt(net[0] * net[0] + net[1] * net[1] + net[2] * net[2]);
}

std::array<float, 4> MdlSimDriver::footContactState(
    float min_normal_force) const {
  std::array<float, 4> state{};
  if (!_model || !_data) return state;

  std::array<int, 4> foot_geom_ids{};
  for (int leg = 0; leg < 4; ++leg) {
    const std::string name = "go2/foot_" + std::to_string(leg + 1);
    foot_geom_ids[leg] = mj_name2id(_model, mjOBJ_GEOM, name.c_str());
  }

  for (int contact_idx = 0; contact_idx < _data->ncon; ++contact_idx) {
    const mjContact& contact = _data->contact[contact_idx];
    if (min_normal_force > 0.0f) {
      mjtNum force[6]{};
      mj_contactForce(_model, _data, contact_idx, force);
      if (std::abs(force[0]) <= min_normal_force) continue;
    }
    for (int leg = 0; leg < 4; ++leg) {
      const int foot_geom = foot_geom_ids[leg];
      if (foot_geom >= 0 &&
          (contact.geom1 == foot_geom || contact.geom2 == foot_geom)) {
        state[leg] = 1.0f;
      }
    }
  }
  return state;
}

// The floor's force on each leg, summed over every contact between the floor
// and that leg's knee body (`go2/knee_{k}`, leg k-1 = FR, FL, HR, HL). The knee
// body holds both the calf mesh and the foot sphere, and the mesh hull reaches
// below the sphere, so a per-foot-geom sum would miss the load.
std::array<float, 12> MdlSimDriver::footContactForces() const {
  std::array<float, 12> forces{};
  if (!_model || !_data) return forces;

  mjtNum sum[12] = {};
  for (int c = 0; c < _data->ncon; ++c) {
    const mjContact& contact = _data->contact[c];
    if (contact.geom1 < 0 || contact.geom2 < 0) continue;
    const int body1 = _model->geom_bodyid[contact.geom1];
    const int body2 = _model->geom_bodyid[contact.geom2];
    const bool floor1 = body1 == 0;
    const bool floor2 = body2 == 0;
    if (floor1 == floor2) continue;  // floor only, no self-contact
    const int leg_body = floor1 ? body2 : body1;
    for (int leg = 0; leg < 4; ++leg) {
      if (leg_body != _knee_body_ids[leg]) continue;
      mjtNum local[6];
      mj_contactForce(_model, _data, c, local);
      // Same convention as baseContactForceNorm: the wrench is the one geom1
      // exerts on geom2, so flip it when the leg is geom1.
      const mjtNum sign = floor1 ? 1.0 : -1.0;
      for (int i = 0; i < 3; ++i) {
        sum[3 * leg + i] +=
            sign * (contact.frame[i] * local[0] + contact.frame[3 + i] * local[1] +
                    contact.frame[6 + i] * local[2]);
      }
      break;
    }
  }
  for (int i = 0; i < 12; ++i) forces[i] = static_cast<float>(sum[i]);
  return forces;
}

int MdlSimDriver::penalizedCollisionCount() const {
  if (!_model || !_data) return 0;
  // MuJoCo folds each URDF fixed foot link into its parent knee body. A
  // foot-ground contact therefore reports the knee as geom_bodyid even though
  // the contacting geom is the named foot sphere. Exclude those four geoms
  // explicitly so ordinary support contacts are not charged as calf strikes.
  std::array<int, 4> foot_geom_ids{};
  for (int leg = 0; leg < 4; ++leg) {
    const std::string name = "go2/foot_" + std::to_string(leg + 1);
    foot_geom_ids[leg] = mj_name2id(_model, mjOBJ_GEOM, name.c_str());
  }
  std::vector<bool> colliding_body(static_cast<std::size_t>(_model->nbody),
                                   false);
  for (int contact_idx = 0; contact_idx < _data->ncon; ++contact_idx) {
    const mjContact& contact = _data->contact[contact_idx];
    mjtNum force[6]{};
    mj_contactForce(_model, _data, contact_idx, force);
    if (std::sqrt(force[0] * force[0] + force[1] * force[1] +
                  force[2] * force[2]) <= 0.1) {
      continue;
    }
    for (const int geom : {contact.geom1, contact.geom2}) {
      if (geom < 0 || geom >= _model->ngeom) continue;
      if (std::find(foot_geom_ids.begin(), foot_geom_ids.end(), geom) !=
          foot_geom_ids.end()) {
        continue;
      }
      const int body = _model->geom_bodyid[geom];
      // The detailed URDF calf mesh reaches into the foot sphere's support
      // patch (unlike Unitree's simplified training collision capsules), so a
      // normal stance also creates a second floor contact on the knee body.
      // Treat contacts inside the corresponding foot sphere's immediate
      // support neighbourhood as foot support. Calf contacts farther up the
      // link remain penalized.
      bool in_foot_support_patch = false;
      for (const int foot_geom : foot_geom_ids) {
        if (foot_geom < 0 || _model->geom_bodyid[foot_geom] != body) continue;
        const mjtNum* foot_position = _data->geom_xpos + 3 * foot_geom;
        const mjtNum dx = contact.pos[0] - foot_position[0];
        const mjtNum dy = contact.pos[1] - foot_position[1];
        const mjtNum dz = contact.pos[2] - foot_position[2];
        if (std::sqrt(dx * dx + dy * dy + dz * dz) <= 0.04) {
          in_foot_support_patch = true;
          break;
        }
      }
      if (in_foot_support_patch) continue;
      const char* name = mj_id2name(_model, mjOBJ_BODY, body);
      if (name && (std::strstr(name, "/hip_") ||
                   std::strstr(name, "/knee_"))) {
        colliding_body[static_cast<std::size_t>(body)] = true;
      }
    }
  }
  return static_cast<int>(
      std::count(colliding_body.begin(), colliding_body.end(), true));
}

void MdlSimDriver::setBaseHeight(mjtNum z) {
  if (!_data) return;
  _data->qpos[2] = z;
  if (_model) {
    mj_forward(_model, _data);
  }
}

void MdlSimDriver::setBasePosition(mjtNum x, mjtNum y, mjtNum z) {
  if (!_data) return;
  _data->qpos[0] = x;
  _data->qpos[1] = y;
  _data->qpos[2] = z;
  if (_model) {
    mj_forward(_model, _data);
  }
}

void MdlSimDriver::setBaseOrientationQuat(
    mjtNum w, mjtNum x, mjtNum y, mjtNum z) {
  if (!_data) return;
  _data->qpos[3] = w;
  _data->qpos[4] = x;
  _data->qpos[5] = y;
  _data->qpos[6] = z;
  if (_model) {
    mj_forward(_model, _data);
  }
}

void MdlSimDriver::setLegJointAnglesDeg(mjtNum abad_deg, mjtNum hip_deg,
                                        mjtNum knee_deg) {
  if (!_model || !_data) return;
  const double deg_to_rad = M_PI / 180.0;
  const double kSideSign[4] = {-1.0, 1.0, -1.0, 1.0};
  const double leg_angles[3] = {abad_deg, hip_deg, knee_deg};

  if (_joint_mapping_valid) {
    for (int leg = 0; leg < 4; ++leg) {
      for (int joint = 0; joint < 3; ++joint) {
        const int axis = leg * 3 + joint;
        const int qpos_adr = _axis_qpos_adr[axis];
        if (qpos_adr < 0 || qpos_adr >= _model->nq) continue;
        double controller_value = leg_angles[joint] * deg_to_rad;
        if (joint == 0) {
          controller_value *= kSideSign[leg];
        }
        _data->qpos[qpos_adr] = controller_value;
      }
    }
    mj_forward(_model, _data);
    return;
  }

  if (_model->nq >= 7 + 12) {
    for (int leg = 0; leg < 4; ++leg) {
      for (int joint = 0; joint < 3; ++joint) {
        int base = 7 + leg * 3;
        double value = leg_angles[joint] * deg_to_rad;
        if (joint == 0) {
          value *= kSideSign[leg];
        }
        _data->qpos[base + joint] = value;
      }
    }
    mj_forward(_model, _data);
  }
}

void MdlSimDriver::resetCommandState_() {
  for (int i = 0; i < 12; ++i) {
    _cmd[i] = MotorHW::cmd_t{};
    _tau[i] = 0.0;
    _state[i] = MotorHW::state_t{};
  }
}

void MdlSimDriver::_updateVisualization() {
  _viz_spheres.clear();
  _viz_arrows.clear();

  if (!_viz_enable) return;
  if (!_data || !_model) return;

  if (!_viz_state_estimator && _mgr) {
    _viz_state_estimator = dynamic_cast<quadruped::MdlStateEstimator*>(
        _mgr->findModule(STATEESTIMATOR_NAME, 0));
  }
  if (!_viz_leg_controller && _mgr) {
    _viz_leg_controller = dynamic_cast<quadruped::MdlLegController*>(
        _mgr->findModule(LEGCONTROLLER_NAME, 0));
  }

  quadruped::StateEstimate<float> state_est;
  const auto* est_ptr = _viz_state_estimator
                            ? _viz_state_estimator->getCheetahStateEstimateHandle()
                            : nullptr;
  const bool have_est = (est_ptr != nullptr);
  if (have_est) {
    state_est = *est_ptr;
  }

  mjtNum base_pos[3] = {0.0, 0.0, 0.0};
  bool have_base_pos = false;

  if (have_est) {
    base_pos[0] = state_est.position(0);
    base_pos[1] = state_est.position(1);
    base_pos[2] = state_est.position(2);
    have_base_pos = true;
  } else if (_external_force_body_id >= 0 &&
             _external_force_body_id < _model->nbody) {
    const mjtNum* xpos = _data->xpos + 3 * _external_force_body_id;
    base_pos[0] = xpos[0];
    base_pos[1] = xpos[1];
    base_pos[2] = xpos[2];
    have_base_pos = true;
  }

  if (have_base_pos && _viz_show_body) {
    _queueSphere(base_pos, _viz_body_radius, _viz_body_rgba);
  }

  auto* leg_controller =
      _viz_leg_controller ? _viz_leg_controller->legController() : nullptr;
  auto* quad = _viz_leg_controller ? _viz_leg_controller->quadruped() : nullptr;

  if (have_est && quad && leg_controller) {
    if (!_viz_model || _viz_quadruped != quad) {
      _viz_model = std::make_unique<FloatingBaseModel<float>>(quad->buildModel());
      _viz_quadruped = quad;
    }

    if (_viz_model) {
      FBModelState<float> state;
      state.bodyOrientation = state_est.orientation;
      state.bodyPosition = state_est.position;
      state.bodyVelocity.setZero();
      for (int i = 0; i < 3; ++i) {
        state.bodyVelocity[i] = state_est.omegaBody(i);
        state.bodyVelocity[i + 3] = state_est.vBody(i);
      }
      state.q = DVec<float>::Zero(cheetah::num_act_joint);
      state.qd = DVec<float>::Zero(cheetah::num_act_joint);
      for (int leg = 0; leg < 4; ++leg) {
        for (int joint = 0; joint < 3; ++joint) {
          const int idx = leg * 3 + joint;
          state.q[idx] = leg_controller->datas[leg].q(joint);
          state.qd[idx] = leg_controller->datas[leg].qd(joint);
        }
      }

      _viz_model->setState(state);
      _viz_model->contactJacobians();

      if (_viz_show_joints) {
        for (int leg = 0; leg < 4; ++leg) {
          for (int axis = 0; axis < 3; ++axis) {
            const Vec3<float> joint_pos =
                _viz_model->getPosition(6 + leg * 3 + axis);
            mjtNum pos[3] = {joint_pos[0], joint_pos[1], joint_pos[2]};
            _queueSphere(pos, _viz_joint_radius, _viz_joint_rgba);
          }
        }
      }

      if (_viz_show_contacts) {
        for (size_t idx : _viz_model->_footIndicesGC) {
          if (idx >= _viz_model->_pGC.size()) continue;
          const auto& foot = _viz_model->_pGC[idx];
          mjtNum pos[3] = {foot[0], foot[1], foot[2]};
          _queueSphere(pos, _viz_contact_radius, _viz_contact_rgba);
        }
      }
    }
  }

  if (_viz_show_foot_cmd) {
    // Foot command visualization disabled in the sim driver to avoid
    // pulling additional controller dependencies into mujocohw.
  }

  if (_external_force_enable &&
      (_external_force_mode == "fixed" || _external_force_mode == "random") &&
      _external_force_body_id >= 0 &&
      _external_force_body_id < _model->nbody) {
    const mjtNum force_norm =
        std::sqrt(_external_force_applied_world[0] *
                      _external_force_applied_world[0] +
                  _external_force_applied_world[1] *
                      _external_force_applied_world[1] +
                  _external_force_applied_world[2] *
                      _external_force_applied_world[2]);
    if (force_norm > 1e-6) {
      const mjtNum* force_pos =
          _data->xipos + 3 * _external_force_body_id;
      _queueArrow(force_pos, _external_force_applied_world, 0.0, 0.0,
                  _viz_force_rgba);
    }
  }
}

// Helper: Quaternion conjugate
void quat_conj(const double q[4], double q_conj[4]) {
  q_conj[0] = q[0];
  q_conj[1] = -q[1];
  q_conj[2] = -q[2];
  q_conj[3] = -q[3];
}

void MdlSimDriver::_initVideo() {
  if (!_video_record) return;
  if (_video_path.empty()) {
    fprintf(stderr, "MdlSimDriver: video_record enabled but video_path is empty; disabling video capture.\n");
    _video_record = false;
    return;
  }

  std::error_code ec;
  const std::filesystem::path video_path(_video_path);
  const std::filesystem::path parent = video_path.parent_path();
  if (!parent.empty() && !std::filesystem::exists(parent, ec)) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      fprintf(stderr,
              "MdlSimDriver: Failed to create video output directory '%s' (%s); disabling video capture.\n",
              parent.string().c_str(), ec.message().c_str());
      _video_record = false;
      return;
    }
  }

  std::ostringstream cmd;
  // Ignore terminal INT/TERM in encoder process so Ctrl+C on parent does not
  // kill ffmpeg before trailer/final fragments are written.
  cmd << "trap '' INT TERM; exec ffmpeg -nostdin -loglevel warning -y "
      << "-f rawvideo -vcodec rawvideo "
      << "-pix_fmt rgb24 -s " << _video_width << "x" << _video_height
      << " -r " << _video_fps
      << " -i - -vf vflip -an -vcodec libx264 -preset ultrafast -tune zerolatency "
      << "-crf 18 -pix_fmt yuv420p "
      << "-movflags +faststart+frag_keyframe+empty_moov+default_base_moof "
      << "\"" << _video_path << "\"";
  _video_pipe = popen(cmd.str().c_str(), "w");
  if (!_video_pipe) {
    _video_record = false;
    fprintf(stderr,
            "MdlSimDriver: Failed to start ffmpeg encoder process. Ensure ffmpeg is installed and in PATH.\n");
    return;
  }
  setvbuf(_video_pipe, nullptr, _IONBF, 0);
  _video_rgb.resize(static_cast<size_t>(_video_width) *
                    static_cast<size_t>(_video_height) * 3);
  _last_video_time = 0;
}

void MdlSimDriver::_closeVideo() {
  std::lock_guard<std::mutex> render_lock(g_render_mutex);
  if (_video_pipe) {
    pclose(_video_pipe);
    _video_pipe = nullptr;
  }
}

void MdlSimDriver::_renderFrame(bool capture_video, bool swap_window) {
  if (!_render_initialized || !_model || !_data) return;
  std::lock_guard<std::mutex> render_lock(g_render_mutex);
  auto close_video_locked = [this]() {
    if (_video_pipe) {
      pclose(_video_pipe);
      _video_pipe = nullptr;
    }
  };

  if (_window) {
    // Rendering can be invoked from worker threads; always bind the window
    // context on entry so MuJoCo draws from the current thread.
    glfwMakeContextCurrent(_window);
  }

#ifdef MDL_SIM_OSMESA
  if (_video_offscreen && _osmesa_ctx) {
    if (!osmesa().MakeCurrent(static_cast<OSMesaContext>(_osmesa_ctx),
                              _osmesa_buffer.data(), GL_UNSIGNED_BYTE,
                              _video_width, _video_height)) {
      close_video_locked();
      _video_record = false;
      return;
    }
  }
#endif

  if (_camera_track && _model && _data) {
    if (_camera_track_body_id == -2) {
      auto try_body = [this](const std::string& name) -> int {
        if (name.empty()) return -1;
        return mj_name2id(_model, mjOBJ_BODY, name.c_str());
      };
      int id = try_body(_camera_track_body);
      if (id < 0) id = try_body("go2/" + _camera_track_body);
      _camera_track_body_id = id;
    }
    if (_camera_track_body_id >= 0) {
      const mjtNum* xpos = _data->xpos + 3 * _camera_track_body_id;
      _cam.lookat[0] = xpos[0] + _camera_track_offset[0];
      _cam.lookat[1] = xpos[1] + _camera_track_offset[1];
      _cam.lookat[2] = xpos[2] + _camera_track_offset[2];
    }
  }

  mjv_updateScene(_model, _data, &_opt, NULL, &_cam, mjCAT_ALL, &_scn);
  _updateVisualization();
  _appendVisualization();

  SimClockHW* clockhw = (SimClockHW*)ClockHW::instance();
  const double sim_time = _data ? _data->time : 0.0;
  auto render_pass = [&](const mjrRect& viewport) {
    mjr_render(viewport, &_scn, &_con);

    char time_text[100];
    snprintf(time_text, sizeof(time_text), "tsim = %.3f s", sim_time);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, time_text, NULL, &_con);

    snprintf(time_text, sizeof(time_text), "treal = %.1f s",
             clockhw ? ((double)clockhw->readRealClock() / 1000000.0) : 0);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPRIGHT, viewport, time_text, NULL, &_con);
  };

  if (capture_video && _video_pipe && !_video_rgb.empty()) {
    bool can_capture = true;
    // Keep file recording independent of window framebuffer state by forcing
    // capture from MuJoCo offscreen buffer at fixed encoder resolution.
    if (_window || _video_offscreen) {
      mjr_setBuffer(mjFB_OFFSCREEN, &_con);
      if (_con.currentBuffer != mjFB_OFFSCREEN) {
        can_capture = false;
      } else if (_con.offWidth != _video_width || _con.offHeight != _video_height) {
        mjr_resizeOffscreen(_video_width, _video_height, &_con);
      }
    }

    if (can_capture) {
      const mjrRect video_viewport = {0, 0, _video_width, _video_height};
      render_pass(video_viewport);

      mjr_readPixels(_video_rgb.data(), nullptr, video_viewport, &_con);
      const size_t frame_bytes =
          static_cast<size_t>(_video_width) * static_cast<size_t>(_video_height) * 3;
      if (!write_all(_video_pipe, _video_rgb.data(), frame_bytes)) {
        DBGPRINT("MdlSimDriver: video pipe write failed; disabling video\n");
        close_video_locked();
        _video_record = false;
      }
    } else {
      DBGPRINT("MdlSimDriver: offscreen buffer unavailable; skipping video frame\n");
    }
  }

  if (swap_window && _window) {
    int win_w = 0;
    int win_h = 0;
    glfwGetFramebufferSize(_window, &win_w, &win_h);
    if (win_w > 0 && win_h > 0) {
      mjr_setBuffer(mjFB_WINDOW, &_con);
      if (_con.currentBuffer == mjFB_WINDOW) {
        const mjrRect window_viewport = {0, 0, win_w, win_h};
        render_pass(window_viewport);
      }
    }
    glfwSwapBuffers(_window);
    glfwPollEvents();
  }
}

// Helper: Quaternion multiplication (a * b)
void quat_mult(const double a[4], const double b[4], double out[4]) {
  out[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  out[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  out[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  out[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}

// Helper: Rotate vector v (length 3) by quaternion q (w,x,y,z), result in v_out
void quat_rotate_inv(const double q[4], const double v[3], double v_out[3]) {
  double q_conj[4];
  quat_conj(q, q_conj);
  double vq[4] = {0, v[0], v[1], v[2]};
  double tmp[4], res[4];
  quat_mult(q_conj, vq, tmp);
  quat_mult(tmp, q, res);
  v_out[0] = res[1];
  v_out[1] = res[2];
  v_out[2] = res[3];
}

// Helper: Quaternion to RPY (roll, pitch, yaw)
void quat_to_rpy(const double q[4], double rpy[3]) {
  // Assuming q = [w, x, y, z]
  double w = q[0], x = q[1], y = q[2], z = q[3];
  // Roll (x-axis rotation)
  double sinr_cosp = 2.0 * (w * x + y * z);
  double cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
  rpy[0] = std::atan2(sinr_cosp, cosr_cosp);
  // Pitch (y-axis rotation)
  double sinp = 2.0 * (w * y - z * x);
  if (std::abs(sinp) >= 1)
    rpy[1] = std::copysign(M_PI / 2, sinp);  // use 90 degrees if out of range
  else
    rpy[1] = std::asin(sinp);
  // Yaw (z-axis rotation)
  double siny_cosp = 2.0 * (w * z + x * y);
  double cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
  rpy[2] = std::atan2(siny_cosp, cosy_cosp);
}
