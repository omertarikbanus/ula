// Unitree Go2 quadruped driven by the quadcontrol WBIC stack.
//
// The class structure follows EnvPool's envpool/mujoco/gym/humanoid.h (see
// THIRD_PARTY_NOTICES.md); dynamics, observation, action and reward are ULA's.
//
// Three task ids share this class, differing only in observation width:
//
//   QuadrupedWBC-v0   54 obs  the actor's base inputs
//   QuadrupedWBC-v2   93 obs  v0 plus 39 force and torque values from the
//                             disturbance estimator and the simulator
//   QuadrupedWBC-v3  105 obs  v2 plus the per-leg force estimate
//
// Every wider observation starts with the 54 values of v0. bump_reflex adds one
// more value at the end of any of them.
//
// Input 0 is the user's forward-speed command. Policies of families 00 and 01
// (docs/policies.md) were trained with their own velocity residual added
// to it.

#ifndef ULA_RL_ENV_QUADRUPED_WBC_H_
#define ULA_RL_ENV_QUADRUPED_WBC_H_

#include <algorithm>
#include <array>
#include <cmath>  // For std::sqrt, std::abs
#include <random>
#include <stdexcept>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"
#include "src/rl_env/quadruped_domain_rand.h"
#include "src/rl_env/wbc_observation.hh"
#include "src/rl_env/wbc_reward.hh"

#include <Eigen/Dense>

#include "control/ControlMessages.hh"
#include "controllers/LegController.h"
#include "estimators/StateEstimatorTypes.hh"
#include "supervisor/RLPipelineRuntime.hh"

namespace mujoco_gym {

struct RLConstants {
  static constexpr int kNumLegs = 4;
  static constexpr int kActionDim = 25;
  // The gait phase delta is the last of the 25 actions; the optional swing
  // height (swing_height_action) follows it.
  static constexpr int kPhaseDeltaIdx = kActionDim - 1;
  static constexpr int kActorObservationDim = 54;
  // v2: the 54 inputs, then est_foot (12), est_body (3), torque (12) and
  // true_foot (12), in that order.
  static constexpr int kExtendedObservationDim = 93;
  // v3: v2, then est_leg (12).
  static constexpr int kLegObservationDim = 105;
  // One past frame of history_frames: inputs 1-8 (velocities, roll, pitch),
  // 10-37 (joints, contact flags) and 50-51 (gait phase), the bump input if
  // there is one, then the action that led to the frame. Frames are 20 ms apart.
  static constexpr int kHistoryInputs = 38;
  static constexpr int kHistoryStride = 2;
  static constexpr int kMaxHistoryFrames = 100;
  // privileged_observations: the trunk's true height over the ground at 15 x 3
  // points (0.4 m behind to 1.0 m ahead of it, along its heading, and 0.17 m to
  // each side), its true body-frame velocity (3), the true foot forces (12).
  static constexpr int kGroundPointsX = 15;
  static constexpr int kGroundPointsY = 3;
  static constexpr int kPrivilegedDim = kGroundPointsX * kGroundPointsY + 15;
};

// The blocks of the v2/v3 tail, in observation order. `obs_blocks` is a comma
// list of these names; a block left out is written as zeros.
enum ObsBlock {
  kEstFoot = 1,
  kEstBody = 2,
  kTorque = 4,
  kTrueFoot = 8,
  kEstLeg = 16
};

inline int ParseObsBlocks(const std::string& list) {
  int mask = 0;
  std::size_t pos = 0;
  while (!list.empty() && pos <= list.size()) {
    std::size_t end = list.find(',', pos);
    if (end == std::string::npos) end = list.size();
    const std::string name = list.substr(pos, end - pos);
    if (name == "est_foot") mask |= kEstFoot;
    else if (name == "est_body") mask |= kEstBody;
    else if (name == "torque") mask |= kTorque;
    else if (name == "true_foot") mask |= kTrueFoot;
    else if (name == "est_leg") mask |= kEstLeg;
    else {
      throw std::invalid_argument(
          "unknown obs_blocks name '" + name +
          "'; expected a comma list of est_foot, est_body, torque, true_foot, "
          "est_leg");
    }
    pos = end + 1;
  }
  return mask;
}

// Source of observation inputs 34-37.
enum class ContactFlags { kSchedule, kNone, kTruth, kEstimate };

inline ContactFlags ParseContactFlags(const std::string& name) {
  if (name == "schedule") return ContactFlags::kSchedule;
  if (name == "none") return ContactFlags::kNone;
  if (name == "truth") return ContactFlags::kTruth;
  if (name == "estimate") return ContactFlags::kEstimate;
  throw std::invalid_argument(
      "unknown contact_flags '" + name +
      "'; expected schedule, none, truth or estimate");
}

// A foot is in contact when the floor's world-z force on it exceeds this.
constexpr float kContactForceN = 1.0f;

class QuadrupedWBCEnvFns {
 public:
  static decltype(auto) DefaultConfig() {
    return MakeDict(
        "frame_skip"_.Bind(5),
        "terminate_when_unhealthy"_.Bind(true),
        // Ground-friction randomisation, matching the Rudin arm (see
        // quadruped_domain_rand.h). Off by default, in training too;
        // evaluation must run on the MJCF plant.
        "wbc_randomize_friction"_.Bind(false),
        // Per-episode initial-CONDITION randomisation: base x/y, attitude and
        // joint angles are perturbed around whatever the sim config reset to,
        // as evaluation/core/initstate.py perturbs them per run. This is a
        // STATE perturbation and touches no command. Default false: training
        // and the matched kim/rudin protocol must be unaffected.
        "wbc_randomize_init"_.Bind(false),
        // Half-ranges, uniform and centred on zero, mirroring initstate.py's.
        // Symmetric about the x-z plane by construction: a distribution that
        // was not would inject the very left/right bias the harness measures.
        "wbc_init_pos_jitter"_.Bind(0.010),       // m,   base x and y
        "wbc_init_rp_jitter"_.Bind(0.010),        // rad, roll and pitch
        "wbc_init_yaw_jitter"_.Bind(0.020),       // rad, heading
        "wbc_init_joint_jitter"_.Bind(0.017453),  // rad, per joint (1 deg)
        // Commanded-speed jitter. A COMMAND perturbation, and deliberately
        // INDEPENDENT of wbc_randomize_init -- the two are orthogonal knobs
        // and neither implies the other. The vectorised evaluation path needs
        // it because one config serves the whole pool, so without it every env
        // rides the same limit cycle; initstate.py measured that commanded
        // speed is what survives to push time, while initial-pose jitter has
        // decayed to 4e-4 m/s by t = 7 s. Default 0.0 (off).
        "wbc_init_speed_jitter"_.Bind(0.0),
        "sim_config_path"_.Bind(
            std::string("/app/src/controller/config/robots/sim/envpool.toml")),
        // TOML text layered over sim_config_path, so that a caller can override
        // settings without a temporary config file.
        "sim_config_overlay"_.Bind(std::string("")),
        "verbose"_.Bind(false),
        // true -> 93-dim (QuadrupedWBC-v2): the 54 inputs plus the four blocks
        // selected by obs_blocks. Turns the disturbance estimator on; it never
        // feeds control.
        "extended_observations"_.Bind(false),
        // true -> 105-dim (QuadrupedWBC-v3): v2 plus est_leg, the per-leg
        // force estimate. Needs extended_observations.
        "leg_observations"_.Bind(false),
        // Comma list from est_foot, est_body, torque, true_foot and (v3)
        // est_leg. Blocks not listed are zeros. Needs extended_observations.
        "obs_blocks"_.Bind(std::string("")),
        // Bump height (m, peak to peak) of the top terrain level; 0 keeps the
        // ground flat. Above 0 the sim config's model needs the "terrain"
        // height field (models/go2/scene_rough.xml).
        "terrain_max_height"_.Bind(0.0),
        // true -> an obstacle course (rough tiles, a hill, blocks, stairs) that
        // gets harder per robot and obstacle kind as the robot crosses it.
        // Needs models/go2/scene_course.xml.
        "terrain_course"_.Bind(false),
        // true -> 26 actions: the last one sets the swing height.
        "swing_height_action"_.Bind(false),
        // true -> the controller steps high for 2 s after a front foot bumps
        // into something, and the observation ends with one more value: the
        // share of those 2 s left. Turns the disturbance estimator on.
        "bump_reflex"_.Bind(false),
        // Above 0, that many past frames follow the policy's inputs, oldest
        // first and 20 ms apart; the last one is the current tick's.
        "history_frames"_.Bind(0),
        // true -> the observation ends with simulator truth, for the critic.
        "privileged_observations"_.Bind(false),
        // Source of inputs 34-37: schedule (the gait schedule), none (zeros),
        // truth (floor force on the foot above kContactForceN) or estimate
        // (hysteresis on footForce() world z).
        "contact_flags"_.Bind(std::string("schedule")),
        // Hysteresis thresholds of the estimated contact flag [N]. The 35/20
        // defaults come from data/contact_calibration; changing them changes
        // how existing C2 checkpoints are evaluated (the manifest does not
        // store them).
        "contact_est_on_n"_.Bind(35.0), "contact_est_off_n"_.Bind(20.0),
        "ctrl_cost_weight"_.Bind(2e-4), "healthy_reward"_.Bind(1.0),
        // Base heights (m) a reset must land between, or it is retried.
        "healthy_z_min"_.Bind(0.20), "healthy_z_max"_.Bind(0.75));
  }
  template <typename Config>
  static int HistoryFrameDim(const Config& conf) {
    return RLConstants::kHistoryInputs + (conf["bump_reflex"_] ? 1 : 0) +
           RLConstants::kActionDim + (conf["swing_height_action"_] ? 1 : 0);
  }
  template <typename Config>
  static decltype(auto) StateSpec(const Config& conf) {
    mjtNum inf = std::numeric_limits<mjtNum>::infinity();
    const int obs_n = (conf["extended_observations"_]
                           ? (conf["leg_observations"_]
                                  ? RLConstants::kLegObservationDim
                                  : RLConstants::kExtendedObservationDim)
                           : RLConstants::kActorObservationDim) +
                      (conf["bump_reflex"_] ? 1 : 0) +
                      conf["history_frames"_] * HistoryFrameDim(conf) +
                      (conf["privileged_observations"_]
                           ? RLConstants::kPrivilegedDim
                           : 0);
    return MakeDict("obs"_.Bind(Spec<mjtNum>({obs_n}, {-inf, inf})),
                    "info:sim_time"_.Bind(Spec<mjtNum>({-1})),
                    "info:force_onset"_.Bind(Spec<mjtNum>({-1})),
                    "info:force_applied"_.Bind(Spec<mjtNum>({3})),
                    "info:force_direction"_.Bind(Spec<int>({-1})),
                    "info:force_requested_impulse"_.Bind(Spec<mjtNum>({-1})),
                    "info:force_ramp_level"_.Bind(Spec<int>({-1})),
                    "info:force_ramp_time"_.Bind(Spec<mjtNum>({-1})),
                    "info:body_height"_.Bind(Spec<mjtNum>({-1})),
                    // Per-leg ground force from the estimator's leg rows (world
                    // frame, N, clamped); zeros unless the estimator runs.
                    "info:leg_force_est"_.Bind(Spec<mjtNum>({12})),
                    // 1 when the floor's world-z force on the foot is above
                    // kContactForceN.
                    "info:contact_true"_.Bind(Spec<mjtNum>({4})),
                    // Bump height of this episode's ground (m, peak to peak).
                    "info:terrain_height"_.Bind(Spec<mjtNum>({-1})),
                    // This robot's course level per obstacle kind, 0 (level
                    // ground) to 8.
                    "info:level_rough"_.Bind(Spec<mjtNum>({-1})),
                    "info:level_hill"_.Bind(Spec<mjtNum>({-1})),
                    "info:level_blocks"_.Bind(Spec<mjtNum>({-1})),
                    "info:level_stairs"_.Bind(Spec<mjtNum>({-1})),
                    // legged_gym's time_out_buf. EnvPool's own `trunc` counts
                    // steps since reset, which the recipe's randomised first
                    // episode length makes wrong, so the flag is explicit.
                    "info:time_out"_.Bind(Spec<int>({-1})),
                    // Controller-independent evaluator rule from simulator
                    // truth: base contact, excessive roll/pitch, or non-finite
                    // rigid-body state. The joint-PD task emits the same key.
                    "info:fall"_.Bind(Spec<int>({-1})),
                    "info:reward_terms"_.Bind(
                        Spec<mjtNum>({ula::env::kRewardTerms})),
                    "info:x_position"_.Bind(Spec<mjtNum>({-1})),
                    "info:y_position"_.Bind(Spec<mjtNum>({-1})),
                    "info:x_velocity"_.Bind(Spec<mjtNum>({-1})),
                    "info:y_velocity"_.Bind(Spec<mjtNum>({-1})));
  }
  template <typename Config>
  static decltype(auto) ActionSpec(const Config& conf) {
    // Action layout (25 dims total):
    // [0] vBody_des.x residual, [1] vBody_des.y residual, [2] yaw_rate residual
    // [3..14] per-leg ground reaction force targets (4 legs x 3): [fx, fy, fz]
    // [15..22] per-leg swing foot residuals (4 legs x 2): [x, y]
    // [23] body-height residual (mapped to +-height_residual_limit, added to
    //      the commanded stance height in MdlRLLocomotionState)
    // [24] gait phase delta_theta (normalized, mapped to 0..kMaxPhaseDelta)
    // [25] swing height, 0.05..0.25 m (only with swing_height_action)
    const int act_n =
        RLConstants::kActionDim + (conf["swing_height_action"_] ? 1 : 0);
    return MakeDict(
        "action"_.Bind(Spec<mjtNum>({-1, act_n}, {-1.0, 1.0})));
  }
};

using QuadrupedWBCEnvSpec = EnvSpec<QuadrupedWBCEnvFns>;

class QuadrupedWBCEnv : public Env<QuadrupedWBCEnvSpec> {
 protected:
  bool terminate_when_unhealthy_, verbose_;
  bool randomize_friction_{false};
  bool randomize_init_;
  double init_speed_jitter_;
  double init_pos_jitter_{0.0};
  double init_rp_jitter_{0.0};
  double init_yaw_jitter_{0.0};
  double init_joint_jitter_{0.0};
  // Dedicated stream: `gen_` is consumed by friction randomisation, so
  // sharing it would make the speed draw depend on whether friction
  // randomisation is on. Seeded from (seed, env_id) alone so left and
  // right pools draw the SAME sequence -- the lateral mirror
  // counterfactual requires episode i to match across directions.
  std::mt19937 init_gen_;
  // The initial-state perturbation gets its OWN stream, for the same reason
  // init_gen_ is separate from gen_: sharing one would make the commanded
  // speed a function of whether pose randomisation is on, re-coupling two
  // knobs that are meant to be independent. init_gen_ keeps the speed
  // sequence it already had, so measurements taken with speed jitter alone
  // remain reproducible.
  std::mt19937 pose_gen_;
  mjtNum friction_{0.0};  // effective contact coefficient in use
  mjtNum ctrl_cost_weight_, healthy_reward_;
  mjtNum healthy_z_min_, healthy_z_max_;

  std::unique_ptr<quadruped::RLPipelineRuntime> runtime_;

  int frame_skip_{};
  int max_episode_steps_{};
  int elapsed_step_{0};
  bool done_{true};

  quadruped::GaitSchedule last_gait_schedule_{};
  quadruped::StateEstimate<float> last_state_est_{};

  // Stance-height reference, refreshed from the controller every step.
  mjtNum desired_h{static_cast<mjtNum>(0.32)};
  std::array<mjtNum, ula::env::kRewardTerms> last_penalties_{};
  std::array<mjtNum, ula::env::kRewardTerms> last_term_rewards_{};
  std::vector<mjtNum> last_action_vector_;
  std::vector<mjtNum> prev_action_vector_;
  mjtNum last_healthy_reward_{0.0};
  bool last_is_healthy_{true};
  std::string last_done_reason_{"init"};
  std::string sim_config_path_{
      "/app/src/controller/config/robots/sim/envpool.toml"};
  std::string sim_config_overlay_;
  bool extended_observations_{false};
  int obs_blocks_{0};  // ObsBlock bits
  ContactFlags contact_flags_{ContactFlags::kSchedule};
  float contact_est_on_n_{};   // set from config; defaults live in DefaultConfig
  float contact_est_off_n_{};
  std::array<bool, RLConstants::kNumLegs> contact_est_{};
  bool leg_observations_{false};
  bool bump_reflex_{false};
  int history_frames_{0};
  int history_frame_dim_{0};
  std::vector<mjtNum> history_;  // every tick's frame, oldest first
  bool privileged_observations_{false};
  // Terrain curriculum: this robot's bump level, from 0 (flat) to
  // kTerrainLevels - 1 (terrain_max_height), and where its episode started.
  static constexpr int kTerrainLevels = 9;
  double terrain_max_height_{0.0};
  int terrain_level_{0};
  // The course has a level per obstacle kind instead.
  bool terrain_course_{false};
  std::array<int, kNumCourseKinds> course_levels_{};
  // The ground and the last bump as the controller estimates them; zeros unless
  // it follows the ground, or has the bump reflex on.
  quadruped::FootstepTargets ground_{};
  std::array<double, 2> episode_start_xy_{};
  std::mt19937 terrain_gen_;

 public:
  QuadrupedWBCEnv(const Spec& spec, int env_id)
      : Env<QuadrupedWBCEnvSpec>(spec, env_id),
        terminate_when_unhealthy_(spec.config["terminate_when_unhealthy"_]),
        verbose_(spec.config["verbose"_]),
        ctrl_cost_weight_(spec.config["ctrl_cost_weight"_]),
        healthy_reward_(spec.config["healthy_reward"_]),
        healthy_z_min_(spec.config["healthy_z_min"_]),
        healthy_z_max_(spec.config["healthy_z_max"_]),
        frame_skip_(spec.config["frame_skip"_]),
        max_episode_steps_(spec.config["max_episode_steps"_]) {
    extended_observations_ = spec.config["extended_observations"_];
    obs_blocks_ = ParseObsBlocks(spec.config["obs_blocks"_]);
    contact_flags_ = ParseContactFlags(spec.config["contact_flags"_]);
    contact_est_on_n_ = static_cast<float>(spec.config["contact_est_on_n"_]);
    contact_est_off_n_ = static_cast<float>(spec.config["contact_est_off_n"_]);
    if (!std::isfinite(contact_est_on_n_) ||
        !std::isfinite(contact_est_off_n_) ||
        contact_est_off_n_ > contact_est_on_n_) {
      throw std::invalid_argument(
          "contact_est_on_n and contact_est_off_n must be finite with "
          "contact_est_off_n <= contact_est_on_n");
    }
    if (obs_blocks_ != 0 && !extended_observations_) {
      throw std::invalid_argument("obs_blocks needs extended_observations");
    }
    leg_observations_ = spec.config["leg_observations"_];
    if (leg_observations_ && !extended_observations_) {
      throw std::invalid_argument("leg_observations needs extended_observations");
    }
    if ((obs_blocks_ & kEstLeg) && !leg_observations_) {
      throw std::invalid_argument(
          "obs_blocks est_leg needs QuadrupedWBC-v3 (leg_observations)");
    }
    terrain_max_height_ = spec.config["terrain_max_height"_];
    if (!std::isfinite(terrain_max_height_) || terrain_max_height_ < 0.0) {
      throw std::invalid_argument("terrain_max_height must be finite and >= 0");
    }
    terrain_course_ = spec.config["terrain_course"_];
    if (terrain_course_ && terrain_max_height_ > 0.0) {
      throw std::invalid_argument(
          "terrain_course and terrain_max_height exclude each other");
    }

    const std::string cfg_sim_path = spec.config["sim_config_path"_];
    if (!cfg_sim_path.empty()) {
      sim_config_path_ = cfg_sim_path;
    }
    sim_config_overlay_ = spec.config["sim_config_overlay"_];
    bump_reflex_ = spec.config["bump_reflex"_];
    privileged_observations_ = spec.config["privileged_observations"_];
    history_frames_ = spec.config["history_frames"_];
    if (history_frames_ < 0 || history_frames_ > RLConstants::kMaxHistoryFrames) {
      throw std::invalid_argument("history_frames must be between 0 and 100");
    }
    history_frame_dim_ = QuadrupedWBCEnvFns::HistoryFrameDim(spec.config);
    if (bump_reflex_) {
      sim_config_overlay_ += "\n[footstep_planner]\nbump_reflex = true\n";
    }
    if (extended_observations_ || contact_flags_ == ContactFlags::kEstimate ||
        bump_reflex_) {
      // Appended, never replacing: the caller's overlay carries its push
      // settings. Only the bump reflex lets the estimator change control.
      sim_config_overlay_ +=
          "\n[state_estimator]\ncontact_consistent_estimator_enable = true\n";
      // The stacked solve only feeds est_foot and est_body.
      if ((obs_blocks_ & (kEstFoot | kEstBody)) == 0) {
        sim_config_overlay_ +=
            "contact_consistent_stacked_solve_enable = false\n";
      }
    }

    {
      static std::mutex s_init_mutex;
      std::lock_guard<std::mutex> lock(s_init_mutex);
      quadruped::RLPipelineRuntime::Options rt_opts;
      rt_opts.env_id = env_id_;
      rt_opts.run_seed = static_cast<unsigned int>(spec.config["seed"_]);
      rt_opts.sim_config_path = sim_config_path_;
      rt_opts.sim_config_overlay = sim_config_overlay_;
      rt_opts.pipeline = quadruped::RLPipelineRuntime::Pipeline::kWbic;
      runtime_ = std::make_unique<quadruped::RLPipelineRuntime>(rt_opts);
      if (!runtime_->initialize()) {
        // Without a runtime the env can never produce a state, and EnvPool
        // would wait for it forever.
        throw std::runtime_error("QuadrupedWBC: cannot start from sim config '" +
                                 sim_config_path_ +
                                 "'; see the [RLPipelineRuntime] error above");
      }
    }

    // One fixed coefficient per env for its whole lifetime, drawn from the
    // pool-wide buckets, exactly as the Rudin arm does. With randomisation off
    // the MJCF's nominal friction stands untouched -- including the
    // `evaluation_friction` robustness cell, which the config applies earlier.
    randomize_friction_ = spec.config["wbc_randomize_friction"_];
    randomize_init_ = spec.config["wbc_randomize_init"_];
    init_speed_jitter_ = spec.config["wbc_init_speed_jitter"_];
    init_pos_jitter_ = spec.config["wbc_init_pos_jitter"_];
    init_rp_jitter_ = spec.config["wbc_init_rp_jitter"_];
    init_yaw_jitter_ = spec.config["wbc_init_yaw_jitter"_];
    init_joint_jitter_ = spec.config["wbc_init_joint_jitter"_];
    // Keyed on (seed, env_id) only -- never on direction or pool identity --
    // so the left and right cells of a mirror pair draw identical speeds.
    {
      std::seed_seq seq{static_cast<std::uint32_t>(spec.config["seed"_]),
                        static_cast<std::uint32_t>(env_id_)};
      init_gen_.seed(seq);
    }
    // Also keyed on (seed, env_id) only -- never on direction or pool
    // identity -- so a mirror pair perturbs identically. The extra word only
    // decorrelates this stream from init_gen_.
    {
      std::seed_seq seq{static_cast<std::uint32_t>(spec.config["seed"_]),
                        static_cast<std::uint32_t>(env_id_), 0x9E3779B9U};
      pose_gen_.seed(seq);
    }
    {
      std::seed_seq seq{static_cast<std::uint32_t>(spec.config["seed"_]),
                        static_cast<std::uint32_t>(env_id_), 0x7E44A1U};
      terrain_gen_.seed(seq);
    }
    friction_ = runtime_->groundFriction();
    if (randomize_friction_) {
      friction_ = FrictionRandomisation::Sample(
          friction_, static_cast<unsigned>(spec.config["seed"_]), &gen_);
      runtime_->setFriction(friction_);
    }
    if (terrain_max_height_ > 0.0) {
      // Fails here, at make(), when the scene cannot hold the top level.
      runtime_->setTerrainHeight(terrain_max_height_);
      runtime_->setTerrainHeight(0.0);
    }
    if (terrain_course_) {
      runtime_->setCourse({});  // also fails here without the course scene
    }

    done_ = false;
    elapsed_step_ = 0;
    desired_h = static_cast<mjtNum>(runtime_->nominalBodyHeight());
    runtime_->stepFrame();
    last_state_est_ = runtime_->stateEstimate();
    last_gait_schedule_ = runtime_->gaitSchedule();
    prev_action_vector_.clear();
  }

  ~QuadrupedWBCEnv() override = default;

  bool IsDone() override { return done_; }

  // Per-episode initial-condition randomisation: base x/y, attitude and joint
  // angles, drawn uniformly and symmetrically about the state resetEpisode()
  // just restored. Applied AFTER that call, which rebuilds the modules and
  // would otherwise wipe anything written earlier.
  //
  // Deliberately touches NO command: the commanded speed is a separate knob
  // (wbc_init_speed_jitter) on a separate RNG stream. Base z and the body
  // velocities are left alone for initstate.py's reason -- perturbing them
  // changes the stand-up sequence rather than perturbing it.
  void PerturbInitialState_() {
    auto draw = [this](double half) {
      return half > 0.0 ? std::uniform_real_distribution<double>(
                              -half, half)(pose_gen_)
                        : 0.0;
    };
    SimRobotState st = runtime_->robotState();
    st.base_pos[0] += draw(init_pos_jitter_);
    st.base_pos[1] += draw(init_pos_jitter_);

    // Small world-frame rotation composed onto the configured attitude.
    const double roll = draw(init_rp_jitter_);
    const double pitch = draw(init_rp_jitter_);
    const double yaw = draw(init_yaw_jitter_);
    const double cr = std::cos(roll * 0.5);
    const double sr = std::sin(roll * 0.5);
    const double cp = std::cos(pitch * 0.5);
    const double sp = std::sin(pitch * 0.5);
    const double cy = std::cos(yaw * 0.5);
    const double sy = std::sin(yaw * 0.5);
    const double dq[4] = {cr * cp * cy + sr * sp * sy,
                          sr * cp * cy - cr * sp * sy,
                          cr * sp * cy + sr * cp * sy,
                          cr * cp * sy - sr * sp * cy};
    const double* q0 = st.base_quat_wxyz;
    const double qn[4] = {
        dq[0] * q0[0] - dq[1] * q0[1] - dq[2] * q0[2] - dq[3] * q0[3],
        dq[0] * q0[1] + dq[1] * q0[0] + dq[2] * q0[3] - dq[3] * q0[2],
        dq[0] * q0[2] - dq[1] * q0[3] + dq[2] * q0[0] + dq[3] * q0[1],
        dq[0] * q0[3] + dq[1] * q0[2] - dq[2] * q0[1] + dq[3] * q0[0]};
    double norm = std::sqrt(qn[0] * qn[0] + qn[1] * qn[1] + qn[2] * qn[2] +
                            qn[3] * qn[3]);
    if (!(norm > 0.0)) {
      norm = 1.0;
    }
    for (int i = 0; i < 4; ++i) {
      st.base_quat_wxyz[i] = qn[i] / norm;
    }

    for (int i = 0; i < 12; ++i) {
      st.q[i] += draw(init_joint_jitter_);
    }
    runtime_->setRobotState(st);
    // setRobotState refreshes the driver's sensor caches, but the module-level
    // state the observation reads was cached by the runtime at the end of
    // resetEpisode(). One control tick republishes it through the estimator,
    // so the health check below and the first observation see the perturbed
    // pose rather than the nominal one.
    runtime_->stepFrame();
  }

  double TerrainHeight_() const {
    return terrain_max_height_ * terrain_level_ / (kTerrainLevels - 1);
  }

  // The same idea per obstacle: crossing one lifts its kind a level (past the
  // top to a random one); a fall on it, or an episode that ended there with
  // less than half the commanded distance covered, drops its kind a level.
  void UpdateCourseLevels_() {
    if (!done_ || elapsed_step_ == 0) return;  // no finished episode
    const double x = runtime_->robotState().base_pos[0];
    const double seconds =
        elapsed_step_ * frame_skip_ * runtime_->stepPeriodSeconds();
    const double commanded =
        runtime_->baseVelocity().body_velocity[0] * seconds;
    const bool failed = last_done_reason_ != "timeout" ||
                        x - episode_start_xy_[0] < 0.5 * commanded;
    constexpr double kReach = 0.4;  // trunk centre to the feet's farthest reach
    for (const SimCourseObstacle& obstacle : runtime_->course()) {
      int& level = course_levels_[obstacle.kind];
      if (x > obstacle.x1) {
        level = level + 1 < kTerrainLevels
                    ? level + 1
                    : std::uniform_int_distribution<int>(
                          0, kTerrainLevels - 1)(terrain_gen_);
        continue;
      }
      if (failed && x > obstacle.x0 - kReach) level = std::max(level - 1, 0);
      break;
    }
  }

  // legged_gym's terrain curriculum (Rudin et al. 2022), per robot: a fall
  // drops it one level; an episode that ran to the time limit and covered at
  // least half its commanded distance lifts it one, and past the top level it
  // restarts at a random level so easier ground stays in the mix. Called at
  // reset, while the simulator still holds the episode's final pose.
  void UpdateTerrainLevel_() {
    if (!done_ || elapsed_step_ == 0) return;  // no finished episode
    if (last_done_reason_ == "unhealthy" ||
        last_done_reason_ == "nonfinite_reward") {
      terrain_level_ = std::max(terrain_level_ - 1, 0);
      return;
    }
    if (last_done_reason_ != "timeout") return;
    const SimRobotState end = runtime_->robotState();
    const double walked = std::hypot(end.base_pos[0] - episode_start_xy_[0],
                                     end.base_pos[1] - episode_start_xy_[1]);
    const auto cmd = runtime_->baseVelocity().body_velocity;
    const double seconds =
        elapsed_step_ * frame_skip_ * runtime_->stepPeriodSeconds();
    if (walked < 0.5 * std::hypot(cmd[0], cmd[1]) * seconds) return;
    terrain_level_ =
        terrain_level_ + 1 < kTerrainLevels
            ? terrain_level_ + 1
            : std::uniform_int_distribution<int>(0, kTerrainLevels - 1)(
                  terrain_gen_);
  }

  void Reset() override {
    if (terrain_max_height_ > 0.0) {
      UpdateTerrainLevel_();  // before done_ and elapsed_step_ are cleared
      runtime_->setTerrainHeight(TerrainHeight_());
    }
    if (terrain_course_) {
      UpdateCourseLevels_();
      std::array<double, kNumCourseKinds> difficulty{};
      for (int k = 0; k < kNumCourseKinds; ++k) {
        difficulty[k] =
            static_cast<double>(course_levels_[k]) / (kTerrainLevels - 1);
      }
      runtime_->setCourse(difficulty);
    }
    last_action_vector_.clear();
    prev_action_vector_.clear();
    history_.clear();
    last_penalties_.fill(static_cast<mjtNum>(0.0));
    last_term_rewards_.fill(static_cast<mjtNum>(0.0));
    contact_est_.fill(false);
    if(verbose_)
      std::cout << "Resetting the environment..." << std::endl;
    done_ = false;
    elapsed_step_ = 0;
    constexpr int kMaxResetAttempts = 3;
    int reset_attempt = 0;
    for (; reset_attempt < kMaxResetAttempts; ++reset_attempt) {
      runtime_->resetEpisode();
      runtime_->setPolicyAction(nullptr, 0);
      // Inside the retry loop on purpose: the health check below then
      // validates the PERTURBED pose, and a retry draws a fresh one.
      if (randomize_init_) {
        PerturbInitialState_();
      }
      last_state_est_ = runtime_->stateEstimate();
      last_gait_schedule_ = runtime_->gaitSchedule();
      ground_ = runtime_->footstepTargets();
      const mjtNum z = static_cast<mjtNum>(last_state_est_.position[2]);
      if ((healthy_z_min_ < z) && (z < healthy_z_max_)) {
        break;
      }
      if (env_id_ == 0) {
        std::cerr << "[QuadrupedWBCEnv] Reset health retry " << (reset_attempt + 1)
                  << "/" << kMaxResetAttempts
                  << " (z=" << z << ", bounds=[" << healthy_z_min_ << ", "
                  << healthy_z_max_ << "])\n";
      }
    }
    if (env_id_ == 0) {
      const mjtNum z = static_cast<mjtNum>(last_state_est_.position[2]);
      std::cout << "[QuadrupedWBCEnv] Reset state env_id=" << env_id_
                << " z=" << z
                << " rpy=[" << static_cast<mjtNum>(last_state_est_.rpy[0]) << ", "
                << static_cast<mjtNum>(last_state_est_.rpy[1]) << ", "
                << static_cast<mjtNum>(last_state_est_.rpy[2]) << "]\n";
    }
    if (init_speed_jitter_ > 0.0) {
      // Gated on its own knob alone -- NOT on randomize_init_. Perturbing the
      // state and perturbing the command are different things.
      //
      // Applied AFTER resetEpisode(): that call re-initialises the command
      // source from the sim config, so a base velocity written before it is
      // silently discarded -- and, for the same reason, the value read here is
      // always the freshly-configured one, never last episode's jittered
      // value. That ordering is what stops the command random-walking across
      // resets; no captured nominal is needed, and under a config that draws a
      // new command each episode this correctly jitters THAT draw.
      //
      // Jitter ONLY the forward component, around whatever the sim config set,
      // so a configured lateral or yaw base is preserved. Uniform and centred
      // on zero, matching initstate.py: a distribution that was not
      // mirror-symmetric would inject the very left/right bias the harness
      // exists to measure.
      std::uniform_real_distribution<double> jitter(-init_speed_jitter_,
                                                    init_speed_jitter_);
      quadruped::RlDesiredVelocity base = runtime_->baseVelocity();
      base.body_velocity[0] = static_cast<float>(
          static_cast<double>(base.body_velocity[0]) + jitter(init_gen_));
      runtime_->setPolicyBaseVelocity(base);
    }
    if (terrain_max_height_ > 0.0 || terrain_course_) {
      const SimRobotState start = runtime_->robotState();
      episode_start_xy_ = {start.base_pos[0], start.base_pos[1]};
    }
    WriteState(0.0, 0.0, 0.0);
    desired_h = static_cast<mjtNum>(runtime_->nominalBodyHeight());
  }

  void Step(const Action& action) override {
    auto action_array = action["action"_];
    auto* act = static_cast<mjtNum*>(action_array.Data());
    std::size_t action_count = action_array.size;
    const std::vector<mjtNum> prev_action = prev_action_vector_;

    bool invalid_action = false;
    for (std::size_t idx = 0; idx < action_count; ++idx) {
      if (!std::isfinite(static_cast<double>(act[idx]))) {
        act[idx] = 0.0;
        invalid_action = true;
      }
    }
    if (invalid_action && env_id_ == 0) {
      std::cerr << "[QuadrupedWBCEnv] Non-finite action detected; replaced with zeros." << std::endl;
    }
    last_action_vector_.assign(act, act + action_count);
    runtime_->setPolicyAction(act, action_count);

    mjtNum ctrl_cost = 0.0;

    for (int i = 0; i < frame_skip_; ++i) {
      runtime_->stepFrame();
      ctrl_cost += runtime_->computeControlCost(ctrl_cost_weight_);
      last_state_est_ = runtime_->stateEstimate();
      last_gait_schedule_ = runtime_->gaitSchedule();
    }

    // The reference height is the controller's, never randomised: the policy
    // observes it, and a fixed one keeps the tracking result unambiguous.
    desired_h = static_cast<mjtNum>(runtime_->nominalBodyHeight());

    // Height, vertical speed and tilt count from the ground the controller
    // estimates, or climbing would cost reward. On flat ground, and when the
    // controller does not follow the ground, these are the world's.
    ground_ = runtime_->footstepTargets();
    const auto& slope = ground_.ground_slope;
    ula::env::RewardInput<mjtNum> in;
    in.command_vx = runtime_->baseVelocity().body_velocity[0];
    in.body_height = desired_h;
    in.forward_velocity = last_state_est_.vBody[0];
    in.velocity = last_state_est_.vWorld.cast<mjtNum>();
    in.velocity[2] -= slope.dot(last_state_est_.vWorld.head<2>());
    in.position = last_state_est_.position.cast<mjtNum>();
    in.position[2] -= ground_.ground_height;
    in.upright = ula::env::upright<mjtNum>(
        last_state_est_.orientation.normalized().cast<mjtNum>(),
        slope.cast<mjtNum>());
    in.omega_body = last_state_est_.omegaBody.cast<mjtNum>();
    in.action = last_action_vector_.data();
    in.previous_action = prev_action.empty() ? nullptr : prev_action.data();
    in.actions = static_cast<int>(last_action_vector_.size());
    const auto reward_result = ula::env::locomotionReward(in);

    bool is_healthy = IsHealthy();
    mjtNum reward = is_healthy ? reward_result.total - KneeLimitPenalty() -
                                     ula::env::swingHeightCost(in.action, in.actions)
                               : static_cast<mjtNum>(-10.0);

    if (!std::isfinite(static_cast<double>(reward))) {
      if (env_id_ == 0) {
        std::cerr << "[QuadrupedWBCEnv] Non-finite reward detected; forcing termination." << std::endl;
      }
      done_ = true;
      last_done_reason_ = "nonfinite_reward";
      last_is_healthy_ = false;
      WriteState(-5.0, ctrl_cost, 0.0);
      return;
    }

    std::copy_n(reward_result.penalty, last_penalties_.size(), last_penalties_.begin());
    std::copy_n(reward_result.term, last_term_rewards_.size(), last_term_rewards_.begin());
    last_healthy_reward_ = is_healthy ? healthy_reward_ : 0.0;
    last_is_healthy_ = is_healthy;
    prev_action_vector_ = last_action_vector_;

    ++elapsed_step_;
    const bool hit_unhealthy = terminate_when_unhealthy_ ? !is_healthy : false;
    const bool hit_timeout = (elapsed_step_ >= max_episode_steps_);
    done_ = done_ || hit_unhealthy || hit_timeout;
    if (done_) {
      if (hit_unhealthy) {
        last_done_reason_ = "unhealthy";
        if (env_id_ == 0) {
          std::cerr << "[QuadrupedWBCEnv] unhealthy terminate at step=" << elapsed_step_
                    << " z=" << static_cast<mjtNum>(last_state_est_.position[2])
                    << " rpy=[" << static_cast<mjtNum>(last_state_est_.rpy[0]) << ", "
                    << static_cast<mjtNum>(last_state_est_.rpy[1]) << ", "
                    << static_cast<mjtNum>(last_state_est_.rpy[2]) << "]"
                    << " v_body=[" << static_cast<mjtNum>(last_state_est_.vBody[0]) << ", "
                    << static_cast<mjtNum>(last_state_est_.vBody[1]) << ", "
                    << static_cast<mjtNum>(last_state_est_.vBody[2]) << "]\n";
        }
      } else if (hit_timeout) {
        last_done_reason_ = "timeout";
      } else {
        last_done_reason_ = "done";
      }
    }
    WriteState(reward, ctrl_cost, last_healthy_reward_);
  }

 private:
  void FillObservation(
      mjtNum* obs, std::size_t obs_count,
      const std::array<float, 12>& foot_forces,
      const std::array<bool, RLConstants::kNumLegs>& contact_true) {
    if (!obs || obs_count == 0) {
      return;
    }

    mjtNum* ptr = obs;
    const mjtNum* obs_end = obs + obs_count;

    auto write_value = [&](mjtNum value) {
      if (ptr < obs_end) {
        *ptr++ = value;
      }
    };

    ula::env::ObservationInput in;
    in.command_vx = runtime_->baseVelocity().body_velocity[0];
    in.ground_height = ground_.ground_height;
    in.body_height = static_cast<float>(desired_h);
    in.estimate = &last_state_est_;
    in.gait = &last_gait_schedule_;
    std::array<float, 12> q{}, qd{};
    in.q = q.data();
    in.qd = qd.data();
    auto* leg_controller = runtime_->legController();
    for (int leg = 0; leg < RLConstants::kNumLegs; ++leg) {
      in.foot[leg].setZero();
      if (leg_controller) {
        const auto& data = leg_controller->datas[leg];
        for (int joint = 0; joint < 3; ++joint) {
          q[3 * leg + joint] = data.q[joint];
          qd[3 * leg + joint] = data.qd[joint];
        }
        in.foot[leg] = data.p;
        if (data.quadruped) in.foot[leg] += data.quadruped->getHipLocation(leg);
      }
      in.contact[leg] = false;  // ContactFlags::kNone stays false
      if (contact_flags_ == ContactFlags::kSchedule) {
        in.contact[leg] = last_gait_schedule_.contact_state[leg] > 0.5f;
      } else if (contact_flags_ == ContactFlags::kTruth) {
        in.contact[leg] = contact_true[leg];
      } else if (contact_flags_ == ContactFlags::kEstimate) {
        in.contact[leg] = contact_est_[leg];
      }
    }
    ptr = ula::env::writeBaseObservation(in, ptr);

    if (extended_observations_) {
      // v2: the blocks of obs_blocks. A block that is not selected is written
      // as zeros without being read.
      const quadruped::MdlWBIC* wbic = runtime_->wbic();
      const Eigen::Matrix3f& to_body = last_state_est_.rBody;  // world -> body
      // A non-finite value passes through to WriteState, which zeroes it and
      // warns.
      auto write_forces = [&](bool on, const auto& world) {
        ptr = ula::env::writeForces(to_body, on ? world.data() : nullptr,
                                    static_cast<int>(world.size() / 3), ptr);
      };
      const bool on_est_foot = wbic && (obs_blocks_ & kEstFoot);
      write_forces(on_est_foot, on_est_foot ? wbic->distFootForce()
                                            : std::array<float, 12>{});
      const bool on_est_body = wbic && (obs_blocks_ & kEstBody);
      write_forces(on_est_body, on_est_body ? wbic->distBodyForce()
                                            : std::array<float, 3>{});
      const bool on_torque = wbic && (obs_blocks_ & kTorque);
      const auto torque =
          on_torque ? wbic->measuredTorque() : std::array<float, 12>{};
      for (float tau : torque) write_value(static_cast<mjtNum>(tau));
      const bool on_true_foot = (obs_blocks_ & kTrueFoot) != 0;
      write_forces(on_true_foot, foot_forces);
      if (leg_observations_) {
        // v3: the per-leg estimate, framed and bounded like true_foot.
        const bool on_est_leg = wbic && (obs_blocks_ & kEstLeg);
        write_forces(on_est_leg, on_est_leg ? wbic->distLegForce()
                                            : std::array<float, 12>{});
      }
    }
    if (bump_reflex_) write_value(static_cast<mjtNum>(ground_.bump));
  }

  // Adds this tick's frame to the history and writes the frames the policy
  // sees. A new episode starts as if the robot had always stood like this.
  void WriteHistory(const mjtNum* policy_obs, std::size_t policy_n, mjtNum* out) {
    std::vector<mjtNum> frame;
    frame.reserve(history_frame_dim_);
    frame.insert(frame.end(), policy_obs + 1, policy_obs + 9);
    frame.insert(frame.end(), policy_obs + 10, policy_obs + 38);
    frame.insert(frame.end(), policy_obs + 50, policy_obs + 52);
    if (bump_reflex_) frame.push_back(policy_obs[policy_n - 1]);
    frame.insert(frame.end(), last_action_vector_.begin(), last_action_vector_.end());
    frame.resize(history_frame_dim_, static_cast<mjtNum>(0.0));  // no action yet
    const std::size_t ticks =
        (history_frames_ - 1) * RLConstants::kHistoryStride + 1;
    if (history_.empty()) {
      for (std::size_t i = 0; i < ticks; ++i) {
        history_.insert(history_.end(), frame.begin(), frame.end());
      }
    } else {
      history_.erase(history_.begin(), history_.begin() + history_frame_dim_);
      history_.insert(history_.end(), frame.begin(), frame.end());
    }
    for (int i = 0; i < history_frames_; ++i) {
      std::copy_n(history_.begin() +
                      i * RLConstants::kHistoryStride * history_frame_dim_,
                  history_frame_dim_, out + i * history_frame_dim_);
    }
  }

  // Simulator truth for the critic, see kPrivilegedDim.
  void WritePrivileged(const SimRobotState& truth,
                       const std::array<float, 12>& foot_forces, mjtNum* out) const {
    const Eigen::Matrix3d to_world =
        Eigen::Quaterniond(truth.base_quat_wxyz[0], truth.base_quat_wxyz[1],
                           truth.base_quat_wxyz[2], truth.base_quat_wxyz[3])
            .normalized()
            .toRotationMatrix();
    const double yaw = std::atan2(to_world(1, 0), to_world(0, 0));
    std::vector<std::array<double, 2>> xy;
    for (int i = 0; i < RLConstants::kGroundPointsX; ++i) {
      for (int j = 0; j < RLConstants::kGroundPointsY; ++j) {
        const double ahead = -0.4 + 0.1 * i, side = 0.17 * (j - 1);
        xy.push_back({truth.base_pos[0] + std::cos(yaw) * ahead - std::sin(yaw) * side,
                      truth.base_pos[1] + std::sin(yaw) * ahead + std::cos(yaw) * side});
      }
    }
    for (double z : runtime_->groundHeights(xy)) {
      *out++ = std::clamp(truth.base_pos[2] - z, -1.0, 2.0);
    }
    const Eigen::Vector3d v =
        to_world.transpose() * Eigen::Map<const Eigen::Vector3d>(truth.lin_vel_world);
    out = std::copy_n(v.data(), 3, out);
    for (int leg = 0; leg < RLConstants::kNumLegs; ++leg) {
      const Eigen::Vector3d f =
          to_world.transpose() *
          Eigen::Map<const Eigen::Vector3f>(&foot_forces[3 * leg]).cast<double>();
      for (int axis = 0; axis < 3; ++axis) *out++ = std::clamp(f[axis], -500.0, 500.0);
    }
  }

  mjtNum KneeLimitPenalty() const {
    auto* leg_controller = runtime_->legController();
    if (!leg_controller) return 0;
    const auto& quad = leg_controller->_quadruped;
    mjtNum knee[RLConstants::kNumLegs];
    for (int leg = 0; leg < RLConstants::kNumLegs; ++leg) {
      knee[leg] = leg_controller->datas[leg].q[2];
    }
    return ula::env::kneeLimitPenalty<mjtNum>(quad._kneeLowerLimit,
                                              quad._kneeUpperLimit, knee);
  }

  // The attitude is the state estimate here and simulator truth in info["fall"]
  // (WriteState).
  bool IsHealthy() {
    const auto& p = last_state_est_.position;
    const auto& rpy = last_state_est_.rpy;
    const float contact = runtime_->baseContactForceNorm();
    const bool healthy = !ula::env::hasFallen<float>(p, rpy, contact);
    if (!healthy && verbose_) {
      std::cout << "[IsHealthy] fall: contact=" << contact << " N, roll=" << rpy[0]
                << ", pitch=" << rpy[1] << ", z=" << p[2] << std::endl;
    }
    return healthy;
  }

  int EncodeDoneReason() const {
    if (!done_) return 0;
    if (last_done_reason_ == "unhealthy") return 1;
    if (last_done_reason_ == "timeout") return 2;
    if (last_done_reason_ == "nonfinite_reward") return 3;
    return 4;
  }

  void PublishDebugFrame(const mjtNum* obs, std::size_t obs_count, mjtNum reward,
                         mjtNum ctrl_cost, mjtNum healthy_reward) {
    if (env_id_ != 0) {
      return;
    }

    quadruped::RLPipelineRuntime::EnvDebugFrame frame;
    frame.env_id = env_id_;
    frame.step = elapsed_step_;
    frame.done = done_ ? 1 : 0;
    frame.done_reason = EncodeDoneReason();
    frame.is_healthy = last_is_healthy_ ? 1 : 0;
    frame.reward_total = static_cast<float>(reward);
    frame.ctrl_cost = static_cast<float>(ctrl_cost);
    frame.healthy_reward = static_cast<float>(healthy_reward);

    const std::size_t action_n =
        std::min(last_action_vector_.size(), frame.action.size());
    for (std::size_t i = 0; i < action_n; ++i) {
      frame.action[i] = static_cast<float>(last_action_vector_[i]);
    }

    if (obs) {
      const std::size_t obs_n = std::min(obs_count, frame.observation.size());
      for (std::size_t i = 0; i < obs_n; ++i) {
        frame.observation[i] = static_cast<float>(obs[i]);
      }
    }

    for (std::size_t i = 0; i < frame.reward_terms.size(); ++i) {
      frame.reward_terms[i] = static_cast<float>(last_term_rewards_[i]);
      frame.reward_penalties[i] = static_cast<float>(last_penalties_[i]);
    }
    for (int i = 0; i < 3; ++i) {
      frame.base_pos[i] = static_cast<float>(last_state_est_.position[i]);
      frame.base_vel_world[i] = static_cast<float>(last_state_est_.vWorld[i]);
    }

    runtime_->setEnvDebugFrame(frame);
  }

  // ------------------------------------------------------------------------

  void WriteState(float reward, mjtNum ctrl_cost, mjtNum healthy_reward) {
    State state = Allocate();
    state["reward"_] = reward;
    const SimForceState force = runtime_->forceState();
    state["info:sim_time"_] = force.time;
    state["info:force_onset"_] = force.onset;
    state["info:force_direction"_] = force.direction;
    state["info:force_requested_impulse"_] = force.requested_impulse;
    state["info:force_ramp_level"_] = force.ramp_level;
    state["info:force_ramp_time"_] = force.ramp_time;
    const SimRobotState truth = runtime_->robotState();
    state["info:body_height"_] = truth.base_pos[2];
    const std::array<float, 12> foot_forces = runtime_->footContactForces();
    std::array<bool, RLConstants::kNumLegs> contact_true{};
    for (int leg = 0; leg < RLConstants::kNumLegs; ++leg) {
      contact_true[leg] = foot_forces[3 * leg + 2] > kContactForceN;
    }
    const quadruped::MdlWBIC* wbic = runtime_->wbic();
    const std::array<float, 12> leg_force =
        wbic ? wbic->distLegForce() : std::array<float, 12>{};
    // Estimated contact: hysteresis on the world-z force of each foot.
    const std::array<float, 12> foot_force_est =
        wbic ? wbic->footForce() : std::array<float, 12>{};
    for (int leg = 0; leg < RLConstants::kNumLegs; ++leg) {
      const float fz = foot_force_est[3 * leg + 2];
      if (fz > contact_est_on_n_) {
        contact_est_[leg] = true;
      } else if (fz < contact_est_off_n_) {
        contact_est_[leg] = false;
      }
    }
    std::copy(leg_force.begin(), leg_force.end(),
              static_cast<mjtNum*>(state["info:leg_force_est"_].Data()));
    std::copy(contact_true.begin(), contact_true.end(),
              static_cast<mjtNum*>(state["info:contact_true"_].Data()));
    state["info:terrain_height"_] = TerrainHeight_();
    state["info:level_rough"_] = course_levels_[kRough];
    state["info:level_hill"_] = course_levels_[kHill];
    state["info:level_blocks"_] = course_levels_[kBlocks];
    state["info:level_stairs"_] = course_levels_[kStairs];
    state["info:time_out"_] =
        (done_ && last_done_reason_ == "timeout") ? 1 : 0;
    const mjtNum qw = truth.base_quat_wxyz[0];
    const mjtNum qx = truth.base_quat_wxyz[1];
    const mjtNum qy = truth.base_quat_wxyz[2];
    const mjtNum qz = truth.base_quat_wxyz[3];
    const mjtNum roll = std::atan2(2 * (qw * qx + qy * qz),
                                  1 - 2 * (qx * qx + qy * qy));
    const mjtNum pitch = std::asin(std::clamp(
        2 * (qw * qy - qz * qx), static_cast<mjtNum>(-1),
        static_cast<mjtNum>(1)));
    bool finite_truth = true;
    for (int i = 0; i < 3; ++i) {
      finite_truth = finite_truth && std::isfinite(truth.base_pos[i]) &&
                     std::isfinite(truth.lin_vel_world[i]);
    }
    const bool common_fall = !finite_truth ||
        runtime_->baseContactForceNorm() > ula::env::kFallContactForceN ||
        std::abs(roll) > ula::env::kFallRollRad ||
        std::abs(pitch) > ula::env::kFallPitchRad;
    state["info:fall"_] = common_fall ? 1 : 0;
    auto reward_terms = state["info:reward_terms"_];
    auto* reward_term_data = static_cast<mjtNum*>(reward_terms.Data());
    for (std::size_t i = 0; i < last_term_rewards_.size(); ++i) {
      reward_term_data[i] = last_term_rewards_[i];
    }
    auto applied = state["info:force_applied"_];
    auto* force_data = static_cast<mjtNum*>(applied.Data());
    for (int i = 0; i < 3; ++i) force_data[i] = force.applied[i];
    auto obs_array = state["obs"_];
    auto* obs = static_cast<mjtNum*>(obs_array.Data());

    // The policy's inputs, its history, then the critic's truth.
    const std::size_t history_n = history_frames_ * history_frame_dim_;
    const std::size_t truth_n =
        privileged_observations_ ? RLConstants::kPrivilegedDim : 0;
    const std::size_t policy_n = obs_array.size - history_n - truth_n;
    FillObservation(obs, policy_n, foot_forces, contact_true);
    if (truth_n > 0) WritePrivileged(truth, foot_forces, obs + policy_n + history_n);
    bool invalid_obs = false;
    for (std::size_t idx = 0; idx < obs_array.size; ++idx) {
      if (idx == policy_n) idx += history_n;  // written below from checked values
      if (idx == obs_array.size) break;
      if (!std::isfinite(static_cast<double>(obs[idx]))) {
        obs[idx] = 0.0;
        invalid_obs = true;
      }
    }
    if (invalid_obs && env_id_ == 0) {
      std::cerr << "[QuadrupedWBCEnv] Non-finite observation detected; replaced with zeros." << std::endl;
    }
    if (history_n > 0) WriteHistory(obs, policy_n, obs + policy_n);
    obs_array.Assign(obs, obs_array.size);

    state["info:x_position"_] = truth.base_pos[0];
    state["info:y_position"_] = truth.base_pos[1];
    state["info:x_velocity"_] = truth.lin_vel_world[0];
    state["info:y_velocity"_] = truth.lin_vel_world[1];

    PublishDebugFrame(obs, policy_n, reward, ctrl_cost, healthy_reward);
  }
};

using QuadrupedWBCEnvPool = AsyncEnvPool<QuadrupedWBCEnv>;

}  // namespace mujoco_gym

#endif  // ULA_RL_ENV_QUADRUPED_WBC_H_
