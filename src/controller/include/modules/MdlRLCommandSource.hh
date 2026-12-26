/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLRLCOMMANDSOURCE_HH
#define QUADRUPED_MDLRLCOMMANDSOURCE_HH

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include "control/ControlMessages.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define RLCOMMANDSOURCE_NAME "MdlRLCommandSource"

class MdlCtGaitScheduler;
class MdlFootstepPlanner;
class MdlRLLocomotionState;

class MdlRLCommandSource : public rtcore::Module {
 public:
  static constexpr std::size_t kPolicyActionDim = 25;
  // A policy may send one more action, the swing height (0.05 to 0.25 m).
  static constexpr std::size_t kSwingHeightIdx = kPolicyActionDim;
  static constexpr std::size_t kMaxPolicyActionDim = kPolicyActionDim + 1;

  enum class Mode {
    kPolicy = 0,
    kTomlFixed = 1,
  };

  MdlRLCommandSource();
  ~MdlRLCommandSource() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  // Overrides the commanded base velocity the policy residual is added to
  // (`policy_base_velocity` in TOML). Exists so an evaluation harness can
  // vary the commanded speed PER ENVIRONMENT inside one vectorised pool:
  // the config is read once at init, so without a setter every env in the
  // pool rides the same limit cycle. See evaluation/core/initstate.py.
  void setPolicyBaseVelocity(const RlDesiredVelocity& base);
  // The user's command, without the policy's residual.
  const RlDesiredVelocity& baseVelocity() const {
    return _mode == Mode::kTomlFixed ? _fixed_desired : _policy_base_desired;
  }
  void setPolicyActionNormalized(const std::array<float, kMaxPolicyActionDim>& action,
                                 std::size_t count);
  // Select a deterministic substream before activation. RLPipelineRuntime
  // assigns one stream per environment and episode so a fixed experiment seed
  // remains replayable without collapsing every worker onto one command.
  void setRandomStream(std::uint64_t stream_id);

  // What the controller tracks: the base command plus the policy's residual.
  const RlDesiredVelocity& desiredVelocity() const { return _effective_desired; }

 private:
  void resolveModules_();
  void loadConfig_();
  void resetPolicyInputs_();
  void samplePolicyBaseVelocity_();
  void applyCommand_();
  static std::string normalizeMode_(std::string mode);
  static float mapRange_(float x, float in_min, float in_max, float out_min,
                         float out_max);

  MdlCtGaitScheduler* _gait_scheduler = nullptr;
  MdlFootstepPlanner* _footstep_planner = nullptr;
  MdlRLLocomotionState* _rl_state = nullptr;

  Mode _mode = Mode::kPolicy;
  bool _config_loaded = false;

  std::array<float, kMaxPolicyActionDim> _policy_action{};
  std::size_t _policy_action_count = 0;

  RlDesiredVelocity _policy_base_desired{};
  bool _policy_random_velocity_enabled = false;
  float _policy_random_vx_min = -0.5f;
  float _policy_random_vx_max = 0.5f;
  float _policy_random_vy_min = -0.3f;
  float _policy_random_vy_max = 0.3f;
  float _policy_random_yaw_min = -0.3f;
  float _policy_random_yaw_max = 0.3f;
  int _policy_random_seed = -1;
  std::uint64_t _policy_random_stream = 0;
  bool _policy_seed_initialized = false;
  std::mt19937 _policy_rng;
  float _policy_linear_limit = 0.5f;
  float _policy_yaw_limit = 0.3f;
  float _force_xy_limit = 50.0f;
  float _force_z_max = 250.0f;
  float _residual_xy_scale = 0.5f;
  // Bound on the body-height residual (m), symmetric about the commanded
  // stance height. 0.05 -> [0.27, 0.37]: the upper end stays 4 cm inside the
  // 0.411 m kinematic ceiling (thigh 0.213 + calf 0.213 folded at the 0.838 rad
  // knee stop, + 0.022 foot radius), where the leg is near-singular vertically
  // and force authority collapses; the lower end keeps 7 cm over the 0.20 m
  // termination floor.
  float _height_residual_limit = 0.05f;
  float _phase_delta_min = 0.0f;
  float _phase_delta_max = 0.0f;

  RlDesiredVelocity _fixed_desired{};
  FootForceTargets _fixed_forces{};
  FootstepResiduals _fixed_residuals{};
  float _fixed_phase_delta = 0.0f;
  RlDesiredVelocity _effective_desired{};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLRLCOMMANDSOURCE_HH
