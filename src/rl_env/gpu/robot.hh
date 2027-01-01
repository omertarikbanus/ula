/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 *
 * One simulated robot of the GPU environment: what it remembers between control
 * ticks and what happens in a tick. All control maths is in control/core; the
 * order of the stages is that of RLPipelineRuntime.
 */

#ifndef ULA_RL_ENV_GPU_ROBOT_HH_
#define ULA_RL_ENV_GPU_ROBOT_HH_

#include <cstdint>

#include "control/core/action.hh"
#include "control/core/base_state.hh"
#include "control/core/body_targets.hh"
#include "control/core/dynamics.hh"
#include "control/core/footsteps.hh"
#include "control/core/force_observer.hh"
#include "control/core/gait.hh"
#include "control/core/leg.hh"
#include "control/core/whole_body.hh"
#include "../wbc_observation.hh"
#include "../wbc_reward.hh"

namespace ula::gpu {

using quadruped::FootstepTargets;
using quadruped::GaitSchedule;
using quadruped::StateEstimate;

// Same for all robots.
struct Settings {
  core::RobotModel<float> model;
  core::ActionConfig action;
  core::GaitConfig gait{{0.0f, 0.5f, 0.5f, 0.0f}, {0.5f, 0.5f, 0.5f, 0.5f}};
  core::FootstepConfig footsteps;
  core::WholeBodyConfig<float> whole_body;
  Vec3<float> kp_joint, kd_joint, max_torque;
  float body_height, dt, knee_upper_limit;
  // Estimates of the external forces: per leg, and also the foot forces and the
  // force on the body that fit together. foot_body_force: which of the two foot
  // forces the bump reflex and the estimated contact flags use.
  bool estimate_forces, solve_foot_body, foot_body_force;
  float force_observer_cutoff;

  // Half-widths of the uniform noise. Position and velocity: of the truth, without
  // the filter; acceleration: of the IMU, with it.
  float noise_q, noise_qd;
  float noise_position, noise_orientation, noise_velocity, noise_omega,
      noise_acceleration;
  // Base position and velocity from the legs and the IMU instead of the simulator.
  bool filter_base;
  core::BaseFilterConfig<float> filter;

  // Start of an episode.
  Vec3<float> start_position, start_leg;  // leg: ab/ad, hip, knee (rad)
  float start_height_noise;
  bool jitter_start;
  Vec3<float> command_min, command_max;
  int max_steps;
  bool stagger;  // random time limit for the first episode of each robot

  // Kicks: changes of the base velocity in the world frame.
  int push_mode;  // 0 none, 1 uniform in a box, 2 one axis at a time
  Vec3<float> push_max;
  float push_ceiling[6], push_none, push_on, push_period;
  int push_first_cycle;

  int observations;  // numbers per robot: 54, 93 or 105
  int observed_blocks;  // env::ObsBlock bits
  env::ContactFlags contact_flags;
  float contact_on, contact_off;  // of the estimated flags (N)
};

// splitmix64 (S. Vigna, public domain).
struct Random {
  std::uint64_t state = 0;

  ULA_HD static std::uint64_t mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  ULA_HD void seed(std::uint64_t run, std::uint64_t robot) {
    state = mix(mix(run + 0x9e3779b97f4a7c15ULL) + robot);
  }
  ULA_HD float unit() {  // [0, 1)
    state += 0x9e3779b97f4a7c15ULL;
    return static_cast<float>(mix(state) >> 40) * (1.0f / 16777216.0f);
  }
  ULA_HD float between(float low, float high) {
    return low + (high - low) * unit();
  }
  ULA_HD float around(float half) {
    return half > 0.0f ? half * (2.0f * unit() - 1.0f) : 0.0f;
  }
};

struct Robot {
  Random random;
  Vec3<float> command;  // the user's [vx, vy, yaw_rate]
  int steps;            // policy steps in this episode
  int time_limit;       // of this episode, in policy steps
  int ticks;            // control ticks in this episode
  float previous_action[core::kActionDim + 1];

  core::GaitState gait;
  core::FootstepState footsteps;
  core::BodyTargetState body;
  core::ForceObserverState<float> observer;
  core::ExternalForceState<float> external_forces;
  Vec4<float> previous_contact;

  // From the last tick.
  StateEstimate<float> estimate;
  core::BaseFilterState<float> filter;
  GaitSchedule schedule;
  Vec2<float> ground_slope;
  float ground_height, bump;
  float leg_force[12], foot_force[12], body_force[3];  // estimates, world frame
  Vec12<float> measured_torque;                        // that they were made from

  // From the last policy step.
  float true_foot_force[12];  // of the floor, world frame
  bool contact_estimate[4];

  // Joints: the newest sensor sample, and what the leg controller last read.
  // The whole-body controller works with the latter, one tick older.
  Vec12<float> sample_q, sample_qd, q, qd;
  Vec3<float> foot[4];  // leg frame, at q

  Vec12<float> q_des, qd_des, tau_ff, kp, kd;  // to the motors
  Vec12<float> torque;                         // applied last
  // Since the last policy step, over physics steps and motors: the sums of |power| and
  // of the squared torque, the largest torque, and how often one was at its limit.
  float effort[4];

  // Kicks.
  float push_phase, last_phase, push_start;  // push_start < 0: not yet
  int cycles, push_window;
};

namespace detail {

ULA_HD inline void clearForces(Robot& r) {
  for (float& f : r.leg_force) f = 0.0f;
  for (float& f : r.foot_force) f = 0.0f;
  for (float& f : r.body_force) f = 0.0f;
}

ULA_HD inline void readLegs(const Settings& s, Robot& r) {
  r.q = r.sample_q;
  r.qd = r.sample_qd;
  const Vec3<float> down(0.0f, 0.0f, -1.0f);  // unused by a point foot
  for (int leg = 0; leg < 4; ++leg) {
    Mat3<float> jacobian;
    core::legKinematics<float>(s.footsteps.legs, leg, r.q.segment<3>(3 * leg),
                               down, r.foot[leg], jacobian);
  }
}

ULA_HD inline void damp(Robot& r) {
  r.q_des.setZero();
  r.qd_des.setZero();
  r.tau_ff.setZero();
  r.kp.setZero();
  r.kd.setZero();
}

// The state estimate of MdlStateEstimator: orientation from a noisy IMU at the trunk's
// origin, position and velocity from the filter on the newest joint samples.
ULA_HD inline void filterBase(const Settings& s, Robot& r, const float* qpos,
                              const float* qvel, const float* qacc, bool first) {
  const Quat<float> orientation(qpos[3], qpos[4], qpos[5], qpos[6]);
  const Vec3<float> gravity(0.0f, 0.0f, 9.81f);
  Vec3<float> rpy = core::detail::rpyFromQuat<float>(orientation);
  Vec3<float> gyro(qvel[3], qvel[4], qvel[5]);
  Vec3<float> acceleration =
      core::rotationFromQuat<float>(core::detail::unitQuat<float>(orientation)) *
      (Vec3<float>(qacc[0], qacc[1], qacc[2]) + gravity);
  for (int i = 0; i < 3; ++i) {
    rpy[i] += r.random.around(s.noise_orientation);
    gyro[i] += r.random.around(s.noise_omega);
    acceleration[i] += r.random.around(s.noise_acceleration);
  }
  core::setOrientation<float>(r.estimate, core::quatFromRpy<float>(rpy), gyro, acceleration);
  Vec3<float> foot[4], foot_velocity[4];
  Vec4<float> contact;
  for (int leg = 0; leg < 4; ++leg) {
    Mat3<float> jacobian;
    core::legKinematics<float>(s.footsteps.legs, leg, r.sample_q.segment<3>(3 * leg),
                               Vec3<float>(0.0f, 0.0f, -1.0f), foot[leg], jacobian);
    foot[leg] += s.footsteps.legs.hip[leg];
    foot_velocity[leg] = jacobian * r.sample_qd.segment<3>(3 * leg);
    contact[leg] = 0.5f * r.schedule.contact_state[leg];  // the filter trusts 0.5 most
  }
  if (first) {
    core::resetBaseFilter<float>(r.filter, Vec3<float>(qpos[0], qpos[1], qpos[2]),
                                 Vec3<float>(qvel[0], qvel[1], qvel[2]),
                                 r.estimate.rBody, foot);
  }
  core::stepBaseFilter<float>(s.filter, r.filter, r.estimate, foot, foot_velocity,
                              contact, nullptr);
}

// The kick of this tick, if one is due.
ULA_HD inline void push(const Settings& s, Robot& r, float ceiling_scale,
                        float* qvel) {
  if (s.push_mode == 0) return;
  const float phase = r.schedule.gait_phase, last = r.last_phase;
  const float time = s.dt * static_cast<float>(r.ticks);
  const bool wrapped = phase < last;
  r.last_phase = phase;
  if (wrapped) ++r.cycles;
  if (r.push_start < 0.0f) {
    const float t = r.push_phase;
    const bool crossed = wrapped ? (t > last || t <= phase) : (t > last && t <= phase);
    if (r.cycles < s.push_first_cycle || !crossed) return;
    r.push_start = time;
  }
  const float elapsed = time - r.push_start;
  const int window = static_cast<int>(elapsed / s.push_period);
  if (window == r.push_window || elapsed - window * s.push_period >= s.push_on) return;
  r.push_window = window;
  if (s.push_mode == 1) {
    for (int i = 0; i < 3; ++i) qvel[i] += r.random.around(s.push_max[i]);
    return;
  }
  if (r.random.unit() < s.push_none) return;
  int direction = static_cast<int>(6.0f * r.random.unit());
  if (direction > 5) direction = 5;
  const bool strong = r.random.unit() < 0.75f;
  const float share = 0.5f * r.random.unit() + (strong ? 0.5f : 0.0f);
  const float kick = share * s.push_ceiling[direction] * ceiling_scale;
  qvel[direction / 2] += direction % 2 == 0 ? kick : -kick;
}

}  // namespace detail

// Sensor samples and state estimate from the simulator's qpos, qvel and qacc. `first`
// in an episode, the filter starts from the true position and velocity.
ULA_HD inline void sense(const Settings& s, Robot& r, const float* qpos,
                         const float* qvel, const float* qacc, bool first = false) {
  for (int j = 0; j < 12; ++j) {
    r.sample_q[j] = qpos[7 + j] + r.random.around(s.noise_q);
    r.sample_qd[j] = qvel[6 + j] + r.random.around(s.noise_qd);
  }
  if (s.filter_base) return detail::filterBase(s, r, qpos, qvel, qacc, first);
  const float half[4] = {s.noise_position, s.noise_orientation, s.noise_velocity,
                         s.noise_omega};
  float noise[12];
  for (int i = 0; i < 12; ++i) noise[i] = r.random.around(half[i / 3]);
  core::setTruth<float>(r.estimate, Vec3<float>(qpos[0], qpos[1], qpos[2]),
                        Quat<float>(qpos[3], qpos[4], qpos[5], qpos[6]),
                        Vec3<float>(qvel[0], qvel[1], qvel[2]),
                        Vec3<float>(qvel[3], qvel[4], qvel[5]), noise);
}

// Puts the robot at the start of an episode and writes qpos (19), qvel (18).
ULA_HD inline void startEpisode(const Settings& s, Robot& r, float* qpos,
                                float* qvel) {
  for (int i = 0; i < 3; ++i) {
    r.command[i] = r.random.between(s.command_min[i], s.command_max[i]);
    qpos[i] = s.start_position[i];
  }
  qpos[2] += r.random.around(s.start_height_noise);
  Vec3<float> rpy = Vec3<float>::Zero();
  for (int leg = 0; leg < 4; ++leg) {
    for (int j = 0; j < 3; ++j) qpos[7 + 3 * leg + j] = s.start_leg[j];
    if (leg % 2 == 0) qpos[7 + 3 * leg] = -s.start_leg[0];
  }
  if (s.jitter_start) {  // the wbc_init_*_jitter values of quadruped_wbc.h
    qpos[0] += r.random.around(0.01f);
    qpos[1] += r.random.around(0.01f);
    // One statement each: the order of a function's arguments is the compiler's.
    rpy[0] = r.random.around(0.01f);
    rpy[1] = r.random.around(0.01f);
    rpy[2] = r.random.around(0.02f);
    for (int j = 0; j < 12; ++j) qpos[7 + j] += r.random.around(0.017453f);
  }
  const Quat<float> orientation = core::quatFromRpy<float>(rpy);
  for (int i = 0; i < 4; ++i) qpos[3 + i] = orientation[i];
  for (int i = 0; i < 18; ++i) qvel[i] = 0.0f;

  r.steps = r.ticks = 0;
  r.time_limit = s.max_steps;
  core::resetGait(r.gait, s.dt);
  core::resetFootsteps(r.footsteps);
  r.body = core::BodyTargetState{};
  r.observer = core::ForceObserverState<float>{};
  r.external_forces = core::ExternalForceState<float>{};
  r.previous_contact.setOnes();
  r.schedule = GaitSchedule{};
  r.ground_slope.setZero();
  r.ground_height = r.bump = 0.0f;
  detail::clearForces(r);
  for (float& f : r.true_foot_force) f = 0.0f;
  for (bool& c : r.contact_estimate) c = false;
  for (float& e : r.effort) e = 0.0f;
  r.measured_torque.setZero();
  r.torque.setZero();
  r.push_phase = r.random.unit();
  r.last_phase = 0.0f;
  r.push_start = -1.0f;
  r.cycles = 0;
  r.push_window = -1;
  detail::damp(r);
  const float still[3] = {0.0f, 0.0f, 0.0f};
  sense(s, r, qpos, qvel, still, true);
  detail::readLegs(s, r);
}

// Everything before the physics of a control tick: motor commands from the
// policy's action, and the kick, which changes qvel. push_scale scales the
// ceilings of push_mode 2.
ULA_HD inline void controlTick(const Settings& s, Robot& r, const float* action,
                               int actions, float push_scale, float* qvel) {
  const core::ActionCommand command =
      core::decodeAction(s.action, action, actions, r.command);
  r.schedule = core::stepGait(s.gait, r.gait, command.phase_delta, s.dt);
  const FootstepTargets footsteps = core::planFootsteps(
      s.footsteps, r.footsteps, r.estimate, r.foot, r.schedule, command.desired,
      command.residuals, s.foot_body_force ? r.foot_force : r.leg_force, s.dt);
  r.ground_slope = footsteps.ground_slope;
  r.ground_height = footsteps.ground_height;
  r.bump = footsteps.bump;
  LocomotionCtrlData<float> targets = core::bodyTargets(
      r.body, r.estimate, r.schedule, footsteps, command.desired, command.forces,
      s.body_height, s.dt);

  core::RobotState<float> state;
  state.orientation = r.estimate.orientation;
  state.position = r.estimate.position;
  state.omega_body = r.estimate.omegaBody;
  state.v_body = r.estimate.vBody;
  state.q = r.q;
  state.qd = r.qd;
  Vec3<float> foot_world[4];
  for (int leg = 0; leg < 4; ++leg) {
    foot_world[leg] = r.estimate.position +
                      r.estimate.rBody.transpose() *
                          (s.footsteps.legs.hip[leg] + r.foot[leg]);
  }
  core::alignSwingStart<float>(r.previous_contact, foot_world, targets);

  core::Dynamics<float> dynamics;
  core::WholeBodyOutput<float> output;
  const bool have_dynamics = core::computeDynamics<float>(s.model, state, dynamics);
  const bool valid = have_dynamics &&
                     // float is enough for the quadratic program with a base weight
                     // well below 10,000 (see solveWholeBody); training uses 50.
                     core::solveWholeBody<float, float>(
                         s.whole_body, state, dynamics, targets, output);
  if (valid) {
    core::applyKneeFloor<float>(s.whole_body.knee_lower_limit, state.q, output);
  }
  r.measured_torque = r.torque;
  if (s.estimate_forces) {
    if (have_dynamics && core::detail::isFinite(r.torque)) {
      core::updateForceObserver<float>(r.observer, state, dynamics, r.torque,
                                       s.force_observer_cutoff, s.dt);
      if (s.solve_foot_body) {
        core::updateExternalForces<float>(r.external_forces, state, dynamics,
                                          r.observer.tau_d, r.torque,
                                          targets.contact_state, r.foot_force,
                                          r.body_force);
      }
      for (int leg = 0; leg < 4; ++leg) {
        const Vec3<float> f = core::legForce<float>(dynamics, r.observer.tau_d, leg,
                                                    core::kForceClampN);
        for (int i = 0; i < 3; ++i) r.leg_force[3 * leg + i] = f[i];
      }
    } else {
      detail::clearForces(r);
    }
  }

  detail::readLegs(s, r);
  if (!valid) {
    detail::damp(r);
  } else {
    const Vec3<float> zero = Vec3<float>::Zero();
    const Mat3<float> none = Mat3<float>::Zero();
    for (int leg = 0; leg < 4; ++leg) {
      const int o = 3 * leg;
      LegControllerCommand<float> leg_command;
      leg_command.tauFeedForward = output.tau_ff.segment<3>(o);
      leg_command.qDes = output.q_des.segment<3>(o);
      leg_command.qdDes = output.qd_des.segment<3>(o);
      leg_command.kpJoint.diagonal() = s.kp_joint;
      leg_command.kdJoint.diagonal() = s.kd_joint;
      const core::JointCommand<float> joints = core::jointCommand<float>(
          leg_command, r.q.segment<3>(o), r.qd.segment<3>(o), zero, zero, none,
          s.max_torque);
      r.q_des.segment<3>(o) = joints.q_des;
      r.qd_des.segment<3>(o) = joints.qd_des;
      r.tau_ff.segment<3>(o) = joints.tau_ff;
      r.kp.segment<3>(o) = joints.kp;
      r.kd.segment<3>(o) = joints.kd;
    }
  }
  detail::push(s, r, push_scale, qvel);
  ++r.ticks;
}

// The torque of motor j, as in MdlSimDriver: a command without damping is damped.
ULA_HD inline float motorTorque(const Settings& s, Robot& r, int j, float q,
                                float qd) {
  const float kp = r.kp[j] > 0.0f ? r.kp[j] : 0.0f;
  const float kd = r.kd[j] > 0.0f ? r.kd[j] : 5.0f;
  const float torque = -kp * (q - r.q_des[j]) - kd * (qd - r.qd_des[j]) + r.tau_ff[j];
  const float limit = s.max_torque[j % 3];
  r.torque[j] = std::isfinite(torque) ? core::clampTo(torque, -limit, limit) : 0.0f;
  const float size = std::fabs(r.torque[j]);
  r.effort[0] += size * std::fabs(qd);
  r.effort[1] += size * size;
  if (size > r.effort[2]) r.effort[2] = size;
  if (size >= 0.99f * limit) r.effort[3] += 1.0f;
  return r.torque[j];
}

// Simulator truth and contact flags at the end of a policy step. foot_force: of
// the floor on each lower leg, world frame.
ULA_HD inline void senseContacts(const Settings& s, Robot& r,
                                 const float* foot_force) {
  const float* estimate = s.foot_body_force ? r.foot_force : r.leg_force;
  for (int i = 0; i < 12; ++i) r.true_foot_force[i] = foot_force[i];
  for (int leg = 0; leg < 4; ++leg) {
    r.contact_estimate[leg] =
        env::estimatedContact(r.contact_estimate[leg], estimate[3 * leg + 2],
                              s.contact_on, s.contact_off);
  }
}

ULA_HD inline bool contactFlag(const Settings& s, const Robot& r, int leg) {
  switch (s.contact_flags) {
    case env::ContactFlags::kSchedule:
      return r.schedule.contact_state[leg] > 0.5f;
    case env::ContactFlags::kTruth:
      return r.true_foot_force[3 * leg + 2] > env::kContactForceN;
    case env::ContactFlags::kEstimate:
      return r.contact_estimate[leg];
    default:
      return false;
  }
}

ULA_HD inline void observe(const Settings& s, const Robot& r, float* out) {
  env::ObservationInput in;
  in.command_vx = r.command[0];
  in.ground_height = r.ground_height;
  in.body_height = s.body_height;
  in.estimate = &r.estimate;
  in.gait = &r.schedule;
  in.q = r.q.data();
  in.qd = r.qd.data();
  for (int leg = 0; leg < 4; ++leg) {
    in.contact[leg] = contactFlag(s, r, leg);
    in.foot[leg] = s.footsteps.legs.hip[leg] + r.foot[leg];
  }
  float* p = env::writeBaseObservation(in, out);
  if (s.observations > env::kBaseObservations) {
    p = env::writeForceBlocks(s.observed_blocks, s.observations == 105,
                              r.estimate.rBody,
                              {r.foot_force, r.body_force, r.measured_torque.data(),
                               r.true_foot_force, r.leg_force},
                              p);
  }
  for (float* x = out; x < p; ++x) {
    if (!std::isfinite(*x)) *x = 0.0f;
  }
}

// Whether the robot has covered at least half the commanded distance since its start.
ULA_HD inline bool keptUp(const Settings& s, const Robot& r) {
  const Vec2<float> walked =
      r.estimate.position.head<2>() - s.start_position.head<2>();
  return walked.norm() >= 0.5f * r.command.head<2>().norm() * s.dt * r.ticks;
}

// Reward of the policy step that has just ended. Returns true if the robot fell.
ULA_HD inline bool judge(const Settings& s, Robot& r, const float* action,
                         int actions, float trunk_force, float& reward) {
  const StateEstimate<float>& e = r.estimate;
  env::RewardInput<float> in;
  in.command_vx = r.command[0];
  in.body_height = s.body_height;
  in.forward_velocity = e.vBody[0];
  in.velocity = e.vWorld;
  in.velocity[2] -= r.ground_slope.dot(e.vWorld.head<2>());
  in.position = e.position;
  in.position[2] -= r.ground_height;
  in.upright = env::upright<float>(e.orientation, r.ground_slope);
  in.omega_body = e.omegaBody;
  in.action = action;
  in.previous_action = r.steps > 0 ? r.previous_action : nullptr;
  in.actions = actions;
  const float knee[4] = {r.q[2], r.q[5], r.q[8], r.q[11]};
  reward = env::locomotionReward<float>(in).total -
           env::kneeLimitPenalty<float>(s.whole_body.knee_lower_limit,
                                        s.knee_upper_limit, knee) -
           env::swingHeightCost<float>(action, actions);
  const bool fell = env::hasFallen<float>(e.position, e.rpy, trunk_force) ||
                    !core::detail::isFinite(r.sample_q) ||
                    !core::detail::isFinite(r.sample_qd) || !std::isfinite(reward);
  if (fell) reward = -10.0f;
  for (int i = 0; i < actions; ++i) r.previous_action[i] = action[i];
  ++r.steps;
  return fell;
}

}  // namespace ula::gpu

#endif  // ULA_RL_ENV_GPU_ROBOT_HH_
