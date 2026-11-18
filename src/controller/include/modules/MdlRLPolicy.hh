/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLRLPOLICY_HH
#define QUADRUPED_MDLRLPOLICY_HH

#include <array>
#include <cstddef>
#include <memory>
#include <string>

#include "rtcore/Module.hh"

namespace rtcore {
class LogServer;
}

namespace quadruped {

#define RLPOLICY_NAME "MdlRLPolicy"

class MdlLegController;
class MdlRLJointPD;
class MdlStateEstimator;
class RemoteStateProvider;

/** \brief Inference backend abstraction for deployed policies.
 *
 * Implemented outside the module stack so the neural-network runtime is a
 * link-time choice: MdlRLPolicyTorch.cc (LibTorch, linked only into the
 * go2 executables via the rlpolicy_torch library) registers its factory at
 * static-initialization time. Builds without it fail cleanly at runtime
 * instead of dragging the dependency into every binary.
 */
class RLPolicyBackend {
 public:
  virtual ~RLPolicyBackend() = default;

  /** \brief Runs one deterministic inference.
   * \return false on any backend failure (caller holds the last action).
   */
  virtual bool forward( const float* obs, std::size_t obs_dim, float* action,
                        std::size_t action_dim ) = 0;
};

/** \brief Installs the backend factory (called by MdlRLPolicyTorch.cc). */
void registerRLPolicyBackendFactory(
    std::unique_ptr<RLPolicyBackend> ( *factory )( const std::string& path ) );

/** \brief Deploys a trained locomotion policy on the robot (RL mode).
 *
 * Runs at the control rate, infers at the training decimation (policy dt),
 * and feeds MdlRLJointPD (joint_pd line; the residual_wbc line dispatches
 * to MdlRLCommandSource instead). The observation layout, scales and
 * clipping replicate quadruped_pd.h::ComputeObservation exactly -- that
 * parity is the contract (see docs/GO2_HARDWARE_MODE_PLAN.md §7).
 *
 * Engage sequence (the reference deployment pattern): HOLD the measured
 * pose, RAMP the joint targets to the default pose over engage_ramp_s,
 * then hand control to the policy. Commands come from the wireless remote
 * when present, else from scripted [rl_policy] values (loopback tests).
 */
class MdlRLPolicy : public rtcore::Module {
 public:
  static constexpr std::size_t kObsDim = 48;
  static constexpr std::size_t kActionDim = 12;

  MdlRLPolicy();
  ~MdlRLPolicy() override;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  bool enabled() const { return _enabled; }
  bool policyRunning() const { return _phase == Phase::kPolicy; }

 private:
  enum class Phase { kHold, kRamp, kPolicy };

  void resolveModules_();
  void _registerLogVars();
  void loadConfig_();
  void updateCommands_( double dt );
  void buildObservation_();
  void dispatchAction_( const std::array<float, kActionDim>& action );

  bool _enabled = false;
  std::string _line = "joint_pd";
  std::string _model_path;
  int _decimation = 10;         // control ticks per policy step (50 Hz)
  double _engage_delay_s = 1.0;
  double _engage_ramp_s = 2.0;
  bool _auto_engage = true;
  // Scripted commands (no remote in loopback tests).
  double _command_vx = 0.0;
  double _command_vy = 0.0;
  double _command_yaw_rate = 0.0;
  double _max_vx = 0.8;
  double _max_vy = 0.5;
  double _max_wz = 1.0;

  std::unique_ptr<RLPolicyBackend> _backend;

  // Resolved modules.
  MdlStateEstimator* _estimator = nullptr;
  MdlLegController* _leg_controller = nullptr;
  MdlRLJointPD* _joint_pd = nullptr;
  RemoteStateProvider* _remote = nullptr;

  // Policy state.
  Phase _phase = Phase::kHold;
  double _phase_t0 = 0.0;
  int _tick_in_policy = 0;
  std::array<float, kObsDim> _obs{};
  std::array<float, kActionDim> _action{};
  std::array<float, kActionDim> _prev_action{};
  std::array<float, kActionDim> _hold_action{};
  double _command[3] = {0.0, 0.0, 0.0};  // vx, vy, heading-rate (obs scale)
  double _heading_des = 0.0;
  bool _backend_ok = false;

  // Logs.
  rtcore::LogServer* _logserver = nullptr;
  std::array<uintptr_t, 4> _log_ids{};
  float _log_infer_us = 0.0f;
  float _log_cmd[3] = {};
  float _log_action[kActionDim] = {};
  float _log_obs_slice[6] = {};  // gravity + commands, parity spot-check
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLRLPOLICY_HH
