/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * Many robots at once, behind a C interface for Python. Compiled by nvcc the
 * robots run on the GPU, one thread each, on the caller's stream; compiled as
 * C++ they run in a loop on the CPU, for tests without a GPU.
 *
 * All arrays are contiguous, row-major and on the device of the robots.
 */

#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#include "dynamics/ParseURDFtoQuadruped.h"
#include "robot.hh"
// Part of this file on purpose: nvcc aligns Eigen's vectors differently in .cu and
// .cpp files, so a separately compiled Quadruped.cpp would read the class wrongly.
#include "src/dynamics/Quadruped.cpp"

namespace {

using namespace ula::gpu;

struct Batch {
  int size = 0;
  Settings settings;           // host copy
  Settings* shared = nullptr;  // where the robots read it
  Robot* robots = nullptr;
  std::string error;

  ~Batch() {
#ifdef __CUDACC__
    cudaFree(shared);
    cudaFree(robots);
#else
    delete[] robots;
#endif
  }
};

#ifdef __CUDACC__

template <class F>
__global__ void runRobots(int n, F f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) f(i);
}

// Calls f(i) for every robot i. Returns 0 or a CUDA error.
template <class F>
int forEach(int n, void* stream, F f) {
  constexpr int kBlock = 64;
  runRobots<<<(n + kBlock - 1) / kBlock, kBlock, 0,
              static_cast<cudaStream_t>(stream)>>>(n, f);
  return static_cast<int>(cudaGetLastError());
}
#define ROBOT [=] __device__

#else

template <class F>
int forEach(int n, void*, F f) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) f(i);
  return 0;
}
#define ROBOT [=]

#endif

// Writes a named setting; false if the name or the count is wrong.
bool set(Settings& s, const std::string& name, const double* v, int n) {
  const auto one = [&](auto& to) {
    if (n != 1) return false;
    to = static_cast<std::decay_t<decltype(to)>>(v[0]);
    return true;
  };
  const auto three = [&](Vec3<float>& to) {
    if (n != 3) return false;
    for (int i = 0; i < 3; ++i) to[i] = static_cast<float>(v[i]);
    return true;
  };
  auto& w = s.whole_body;
  auto& a = s.action;
  if (name == "kp_ori") return three(w.kp_ori);
  if (name == "kd_ori") return three(w.kd_ori);
  if (name == "kp_body") return three(w.kp_body);
  if (name == "kd_body") return three(w.kd_body);
  if (name == "kp_foot") return three(w.kp_foot);
  if (name == "kd_foot") return three(w.kd_foot);
  if (name == "contact_mu") return one(w.contact_mu);
  if (name == "base_weight") return one(w.base_weight);
  if (name == "kp_joint") return three(s.kp_joint);
  if (name == "kd_joint") return three(s.kd_joint);
  if (name == "max_torque") return three(s.max_torque);
  if (name == "body_height") return one(s.body_height);
  if (name == "dt") return one(s.dt);
  if (name == "linear_limit") return one(a.linear_limit);
  if (name == "yaw_limit") return one(a.yaw_limit);
  if (name == "force_xy_limit") return one(a.force_xy_limit);
  if (name == "force_z_max") return one(a.force_z_max);
  if (name == "residual_xy_scale") return one(a.residual_xy_scale);
  if (name == "height_limit") return one(a.height_limit);
  if (name == "phase_delta_min") return one(a.phase_delta_min);
  if (name == "phase_delta_max") return one(a.phase_delta_max);
  if (name == "range_cap") return three(a.range_cap);
  if (name == "follow_ground") return one(s.footsteps.follow_ground);
  if (name == "bump_reflex") return one(s.footsteps.bump_reflex);
  if (name == "estimate_forces") return one(s.estimate_forces);
  if (name == "solve_foot_body") return one(s.solve_foot_body);
  if (name == "foot_body_force") return one(s.foot_body_force);
  if (name == "force_observer_cutoff") return one(s.force_observer_cutoff);
  if (name == "noise_q") return one(s.noise_q);
  if (name == "noise_qd") return one(s.noise_qd);
  if (name == "noise_position") return one(s.noise_position);
  if (name == "noise_orientation") return one(s.noise_orientation);
  if (name == "noise_velocity") return one(s.noise_velocity);
  if (name == "noise_omega") return one(s.noise_omega);
  if (name == "noise_acceleration") return one(s.noise_acceleration);
  if (name == "filter_base") return one(s.filter_base);
  if (name == "filter") {
    if (n != 7) return false;
    const auto f = [&](int i) { return static_cast<float>(v[i]); };
    s.filter = {f(0), f(1), f(2), f(3), f(4), f(5), f(6)};
    return true;
  }
  if (name == "start_position") return three(s.start_position);
  if (name == "start_leg") return three(s.start_leg);
  if (name == "start_height_noise") return one(s.start_height_noise);
  if (name == "jitter_start") return one(s.jitter_start);
  if (name == "command_min") return three(s.command_min);
  if (name == "command_max") return three(s.command_max);
  if (name == "max_steps") return one(s.max_steps);
  if (name == "stagger") return one(s.stagger);
  if (name == "push_mode") return one(s.push_mode);
  if (name == "push_max") return three(s.push_max);
  if (name == "push_ceiling") {
    if (n != 6) return false;
    for (int i = 0; i < 6; ++i) s.push_ceiling[i] = static_cast<float>(v[i]);
    return true;
  }
  if (name == "push_none") return one(s.push_none);
  if (name == "push_on") return one(s.push_on);
  if (name == "push_period") return one(s.push_period);
  if (name == "push_first_cycle") return one(s.push_first_cycle);
  if (name == "observations") return one(s.observations);
  if (name == "observed_blocks") return one(s.observed_blocks);
  if (name == "contact_flags") return one(s.contact_flags);
  if (name == "contact_on") return one(s.contact_on);
  if (name == "contact_off") return one(s.contact_off);
  return false;
}

}  // namespace

extern "C" {

// 1 if the robots run on the GPU.
int ula_batch_on_gpu() {
#ifdef __CUDACC__
  return 1;
#else
  return 0;
#endif
}

// Null on failure, with a message on stderr. `names` are separated by newlines,
// `counts` says how many of `values` belong to each.
void* ula_batch_create(const char* urdf, int size, unsigned long long seed,
                       const char* names, const int* counts, const double* values) {
  auto batch = std::make_unique<Batch>();
  batch->size = size;
  Settings& s = batch->settings;
  bool ok = false;
  try {
    auto robot = ParseURDFtoQuadruped<float>(urdf, RobotType::MINI_CHEETAH, &ok, false);
    if (ok) {
      s.model = robot.robotModel();
      s.footsteps.legs = robot.legGeometry();
      s.whole_body.knee_lower_limit = robot._kneeLowerLimit;
      s.knee_upper_limit = robot._kneeUpperLimit;
      s.action.use_range_cap = true;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ula_batch_create: %s\n", e.what());
  }
  if (!ok) {
    std::fprintf(stderr, "ula_batch_create: cannot read %s\n", urdf);
    return nullptr;
  }
  std::stringstream list(names);
  for (std::string name; std::getline(list, name);) {
    if (!set(s, name, values, *counts)) {
      std::fprintf(stderr, "ula_batch_create: bad setting %s\n", name.c_str());
      return nullptr;
    }
    values += *counts++;
  }
#ifdef __CUDACC__
  if (cudaMalloc(&batch->shared, sizeof(Settings)) != cudaSuccess ||
      cudaMalloc(&batch->robots, size * sizeof(Robot)) != cudaSuccess ||
      cudaMemcpy(batch->shared, &s, sizeof(Settings), cudaMemcpyHostToDevice) !=
          cudaSuccess) {
    std::fprintf(stderr, "ula_batch_create: no GPU memory\n");
    return nullptr;
  }
#else
  batch->robots = new Robot[size];
  batch->shared = &s;
#endif
  Robot* robots = batch->robots;
  const int error = forEach(size, nullptr, ROBOT(int i) {
    new (robots + i) Robot();  // GPU memory comes without any values
    robots[i].random.seed(seed, i);
  });
  if (error) {
    std::fprintf(stderr, "ula_batch_create: CUDA error %d\n", error);
    return nullptr;
  }
  return batch.release();
}

void ula_batch_delete(void* handle) { delete static_cast<Batch*>(handle); }

// Starts an episode where mask is true (everywhere if it is null) and writes
// the first observation of those robots.
int ula_batch_start(void* handle, const bool* mask, float* qpos, float* qvel,
                    float* warmstart, float* obs, void* stream) {
  const Batch& b = *static_cast<Batch*>(handle);
  const Settings* s = b.shared;
  Robot* robots = b.robots;
  return forEach(b.size, stream, ROBOT(int i) {
    if (mask && !mask[i]) return;
    Robot& r = robots[i];
    startEpisode(*s, r, qpos + 19 * i, qvel + 18 * i);
    if (!mask && s->stagger) {
      r.time_limit = 1 + static_cast<int>(r.random.unit() * s->max_steps);
    }
    for (int j = 0; j < 18; ++j) warmstart[18 * i + j] = 0.0f;
    observe(*s, robots[i], obs + s->observations * i);
  });
}

int ula_batch_control(void* handle, const float* action, int actions,
                      float push_scale, float* qvel, void* stream) {
  const Batch& b = *static_cast<Batch*>(handle);
  const Settings* s = b.shared;
  Robot* robots = b.robots;
  return forEach(b.size, stream, ROBOT(int i) {
    controlTick(*s, robots[i], action + actions * i, actions, push_scale,
                qvel + 18 * i);
  });
}

int ula_batch_torque(void* handle, const float* qpos, const float* qvel,
                     float* ctrl, void* stream) {
  const Batch& b = *static_cast<Batch*>(handle);
  const Settings* s = b.shared;
  Robot* robots = b.robots;
  return forEach(b.size, stream, ROBOT(int i) {
    for (int j = 0; j < 12; ++j) {
      ctrl[12 * i + j] = motorTorque(*s, robots[i], j, qpos[19 * i + 7 + j],
                                     qvel[18 * i + 6 + j]);
    }
  });
}

int ula_batch_sense(void* handle, const float* qpos, const float* qvel,
                    const float* qacc, void* stream) {
  const Batch& b = *static_cast<Batch*>(handle);
  const Settings* s = b.shared;
  Robot* robots = b.robots;
  return forEach(b.size, stream, ROBOT(int i) {
    sense(*s, robots[i], qpos + 19 * i, qvel + 18 * i, qacc + 18 * i);
  });
}

// End of a policy step: reward, end of episode, observation. contact_force: world
// frame, 15 numbers per robot, the floor's force on the four lower legs and then
// the force of all contacts on the trunk. kept_up: whether the robot has covered at
// least half the commanded distance, for the ground's levels. effort: 4 numbers, see
// Robot.
int ula_batch_finish(void* handle, const float* action, int actions,
                     const float* contact_force, float* obs, float* reward,
                     bool* fell, bool* timeout, bool* kept_up, float* effort,
                     void* stream) {
  const Batch& b = *static_cast<Batch*>(handle);
  const Settings* s = b.shared;
  Robot* robots = b.robots;
  return forEach(b.size, stream, ROBOT(int i) {
    Robot& r = robots[i];
    const float* force = contact_force + 15 * i;
    const float trunk = Vec3<float>(force[12], force[13], force[14]).norm();
    senseContacts(*s, r, force);
    fell[i] = judge(*s, r, action + actions * i, actions, trunk, reward[i]);
    timeout[i] = !fell[i] && r.steps >= r.time_limit;
    kept_up[i] = keptUp(*s, r);
    for (int k = 0; k < 4; ++k) {
      effort[4 * i + k] = r.effort[k];
      r.effort[k] = 0.0f;
    }
    observe(*s, r, obs + s->observations * i);
  });
}

// For tests: the motor commands (q_des, qd_des, tau_ff, kp, kd; 12 each).
int ula_batch_commands(void* handle, float* out, void* stream) {
  const Batch& b = *static_cast<Batch*>(handle);
  Robot* robots = b.robots;
  return forEach(b.size, stream, ROBOT(int i) {
    const Robot& r = robots[i];
    float* p = out + 60 * i;
    for (int j = 0; j < 12; ++j) {
      p[j] = r.q_des[j];
      p[12 + j] = r.qd_des[j];
      p[24 + j] = r.tau_ff[j];
      p[36 + j] = r.kp[j];
      p[48 + j] = r.kd[j];
    }
  });
}

}  // extern "C"
