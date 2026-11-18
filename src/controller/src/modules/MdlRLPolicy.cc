/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#include "modules/MdlRLPolicy.hh"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "core/RemoteState.hh"
#include "estimators/StateEstimatorTypes.hh"
#include "modules/MdlLegController.hh"
#include "modules/MdlRLJointPD.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ClockHW.hh"
#include "core/LogVars.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

namespace {

std::unique_ptr<RLPolicyBackend> ( *g_backend_factory )( const std::string& ) =
    nullptr;

// Observation scales, QuadrupedPD-v1 / GO2RoughCfg (parity contract).
constexpr double kLinVelScale = 2.0;
constexpr double kAngVelScale = 0.25;
constexpr double kDofVelScale = 0.05;
constexpr double kCmdScale[3] = {2.0, 2.0, 0.25};
constexpr double kClipObs = 100.0;
constexpr double kClipAction = 100.0;
constexpr double kZeroCmdSpeed = 0.2;  // env rule: zero small xy commands
constexpr double kHeadingGain = 0.5;   // env heading-mode gain

double wrapToPi( double a ) {
  while ( a > M_PI ) a -= 2.0 * M_PI;
  while ( a < -M_PI ) a += 2.0 * M_PI;
  return a;
}

int64_t steadyUs() {
  static const std::chrono::time_point<std::chrono::steady_clock> epoch =
      std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - epoch )
      .count();
}

}  // namespace

void registerRLPolicyBackendFactory(
    std::unique_ptr<RLPolicyBackend> ( *factory )( const std::string& ) ) {
  g_backend_factory = factory;
}

MdlRLPolicy::MdlRLPolicy() : rtcore::Module( RLPOLICY_NAME, 0, MULTI_USER ) {}

MdlRLPolicy::~MdlRLPolicy() = default;

void MdlRLPolicy::init() {
  loadConfig_();
  if ( !_enabled ) return;

  if ( g_backend_factory == nullptr ) {
    _mgr->fatalError(
        RLPOLICY_NAME,
        "[rl_policy] enabled but no inference backend is linked: build the "
        "go2 executables with the rlpolicy_torch backend" );
  }
  _backend = g_backend_factory( _model_path );
  if ( !_backend ) {
    _mgr->fatalError( RLPOLICY_NAME, "could not load policy '%s'",
                      _model_path.c_str() );
  }
  _mgr->message( "MdlRLPolicy: loaded '%s' (line %s, decimation %d)",
                 _model_path.c_str(), _line.c_str(), _decimation );
  _registerLogVars();  // early; see the note in _registerLogVars()

  // One warmup inference before the control loop starts: torch's first
  // forward lazily initializes its dispatcher and allocator (~40 ms of pure
  // CPU, no syscalls). Paid inside the loop it is a real control stall --
  // it used to trip the driver's loop-stall monitor and latch the estop at
  // RL-mode entry. Paid here it is free, and the discarded zero-input
  // output exercises exactly the deployment code path. A failure here is
  // fatal: a backend that cannot infer on zero input will not infer during
  // control either, and running on would mean silently holding actions.
  std::array<float, kObsDim> warm_obs{};
  std::array<float, kActionDim> warm_action{};
  if ( !_backend->forward( warm_obs.data(), kObsDim, warm_action.data(),
                           kActionDim ) ) {
    _mgr->fatalError( RLPOLICY_NAME, "warmup inference failed for '%s'",
                      _model_path.c_str() );
  }
}

void MdlRLPolicy::uninit() {
  // Shared teardown: revalidates the LogServer pointer (core-module
  // teardown can destroy it before this module goes away).
  quadruped::unregisterLogVars( _mgr, _logserver, _log_ids.data(),
                                _log_ids.size() );
  _backend.reset();
  _estimator = nullptr;
  _leg_controller = nullptr;
  _joint_pd = nullptr;
  _remote = nullptr;
}

void MdlRLPolicy::_registerLogVars() {
  // Idempotent. Tried from init() (the LogServer may not exist yet),
  // activate() and the first update() -- whichever finds it first wins.
  // Registering as early as possible matters: the supervisor's logger
  // refuses new variables once a log job has started, and RL-mode entry
  // can come minutes after bring-up.
  if ( !_enabled || _logserver ) return;
  _logserver = dynamic_cast<rtcore::LogServer*>(
      _mgr->findModule( LOGSERVER_NAME, 0 ) );
  if ( !_logserver ) return;
  _log_ids[0] = _logserver->registerVar(
      rtcore::LOG_FLOAT, 1, RLPOLICY_NAME, "infer_us",
      reinterpret_cast<unsigned char*>( &_log_infer_us ) );
  _log_ids[1] = _logserver->registerVar(
      rtcore::LOG_FLOAT, 3, RLPOLICY_NAME, "cmd",
      reinterpret_cast<unsigned char*>( _log_cmd ) );
  _log_ids[2] = _logserver->registerVar(
      rtcore::LOG_FLOAT, kActionDim, RLPOLICY_NAME, "action",
      reinterpret_cast<unsigned char*>( _log_action ) );
  _log_ids[3] = _logserver->registerVar(
      rtcore::LOG_FLOAT, 6, RLPOLICY_NAME, "obs_slice",
      reinterpret_cast<unsigned char*>( _log_obs_slice ) );
}

void MdlRLPolicy::activate() {
  if ( !_enabled ) return;
  resolveModules_();
  _registerLogVars();

  // Fresh engage sequence on every activation.
  _phase = Phase::kHold;
  _phase_t0 = _mgr->readTime();
  _tick_in_policy = 0;
  _prev_action.fill( 0.0f );
  _action.fill( 0.0f );
}

void MdlRLPolicy::deactivate() {
  // Hold the default pose (zero action) while inactive: MdlRLJointPD keeps
  // applying whatever action was last set, so clear it.
  if ( _joint_pd ) _joint_pd->resetPolicyAction();
}

void MdlRLPolicy::resolveModules_() {
  if ( !_mgr ) return;
  if ( !_estimator ) {
    _estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule( "MdlStateEstimator", 0 ) );
  }
  if ( !_leg_controller ) {
    _leg_controller = dynamic_cast<MdlLegController*>(
        _mgr->findModule( "MdlLegController", 0 ) );
  }
  if ( !_joint_pd ) {
    _joint_pd = dynamic_cast<MdlRLJointPD*>(
        _mgr->findModule( "MdlRLJointPD", 0 ) );
  }
  if ( !_remote ) {
    if ( auto* m = _mgr->findModule( "MdlUnitreeDriver", 0 ) ) {
      _remote = dynamic_cast<RemoteStateProvider*>( m );
    }
  }
}

void MdlRLPolicy::loadConfig_() {
  if ( !_mgr ) return;
  rtcore::ConfigTable cfg;
  if ( !_mgr->getConfigTable( "rl_policy", cfg ) ) return;

  _enabled = cfg.getBool( "enabled", false );
  _line = cfg.getString( "line", _line );
  _model_path = cfg.getString( "model_path", _model_path );
  _decimation = static_cast<int>( cfg.getInt( "decimation", _decimation ) );
  _engage_delay_s = cfg.getDouble( "engage_delay_s", _engage_delay_s );
  _engage_ramp_s = cfg.getDouble( "engage_ramp_s", _engage_ramp_s );
  _auto_engage = cfg.getBool( "auto_engage", _auto_engage );
  _command_vx = cfg.getDouble( "command_vx", _command_vx );
  _command_vy = cfg.getDouble( "command_vy", _command_vy );
  _command_yaw_rate = cfg.getDouble( "command_yaw_rate", _command_yaw_rate );

  // Command limits live in [go2_safety]. Only max_vx/max_vy/max_wz are
  // read here (RL command clamping); fall_roll/fall_pitch/fall_height and
  // deadman_required are enforced by MdlGo2Safety.
  rtcore::ConfigTable safety;
  if ( _mgr->getConfigTable( "go2_safety", safety ) ) {
    _max_vx = safety.getDouble( "max_vx", _max_vx );
    _max_vy = safety.getDouble( "max_vy", _max_vy );
    _max_wz = safety.getDouble( "max_wz", _max_wz );
  }

  if ( _enabled && _line != "joint_pd" ) {
    _mgr->fatalError( RLPOLICY_NAME,
                      "unsupported rl_policy line '%s' (joint_pd only)",
                      _line.c_str() );
  }
  if ( _enabled && _model_path.empty() ) {
    _mgr->fatalError( RLPOLICY_NAME,
                      "[rl_policy] enabled without model_path" );
  }
}

void MdlRLPolicy::updateCommands_( double dt ) {
  double vx = _command_vx;
  double vy = _command_vy;
  double yaw_rate = _command_yaw_rate;

  RemoteState remote;
  const bool has_remote = _remote && _remote->getRemoteState( remote );
  if ( has_remote && remote.fresh ) {
    // Reference mapping: cmd = [ly, -lx, -rx] * limits.
    vx = static_cast<double>( remote.ly ) * _max_vx;
    vy = -static_cast<double>( remote.lx ) * _max_vy;
    yaw_rate = -static_cast<double>( remote.rx ) * _max_wz;
  }

  // Env parity: commands below the deadband are zeroed.
  if ( std::hypot( vx, vy ) <= kZeroCmdSpeed ) {
    vx = 0.0;
    vy = 0.0;
  }

  // Heading-mode command: the policy observes a heading-rate error, not a
  // raw yaw rate (GO2RoughCfg heading_command semantics).
  _heading_des = wrapToPi( _heading_des + yaw_rate * dt );
  const double yaw = _estimator ? _estimator->getCheetahStateEstimate().rpy[2]
                                : 0.0;
  const double heading_rate =
      std::clamp( kHeadingGain * wrapToPi( _heading_des - yaw ), -1.0, 1.0 );

  _command[0] = vx;
  _command[1] = vy;
  _command[2] = heading_rate;
}

void MdlRLPolicy::buildObservation_() {
  const auto& est = _estimator->getCheetahStateEstimate();
  const auto& leg = _leg_controller->legController();
  const auto& q_default = _joint_pd->defaultJointPosition();

  std::size_t i = 0;
  // [0:3) base linear velocity, body frame.
  for ( int k = 0; k < 3; ++k, ++i ) _obs[i] = est.vBody[k] * kLinVelScale;
  // [3:6) base angular velocity, body frame.
  for ( int k = 0; k < 3; ++k, ++i ) _obs[i] = est.omegaBody[k] * kAngVelScale;
  // [6:9) projected gravity, body frame: R^T * (0, 0, -1).
  const Eigen::Vector3f gravity =
      est.rBody.transpose() * Eigen::Vector3f( 0.0f, 0.0f, -1.0f );
  for ( int k = 0; k < 3; ++k, ++i ) _obs[i] = gravity[k];
  for ( int k = 0; k < 3; ++k ) _log_obs_slice[k] = gravity[k];
  // [9:12) commands (heading-rate in slot 2).
  for ( int k = 0; k < 3; ++k, ++i )
    _obs[i] = static_cast<float>( _command[k] * kCmdScale[k] );
  for ( int k = 0; k < 3; ++k )
    _log_obs_slice[3 + k] = _obs[9 + k];
  // [12:24) joint positions relative to default.
  for ( int leg_id = 0; leg_id < 4; ++leg_id ) {
    for ( int j = 0; j < 3; ++j, ++i ) {
      const int axis = leg_id * 3 + j;
      _obs[i] = leg->datas[leg_id].q[j] - q_default[axis];
    }
  }
  // [24:36) joint velocities.
  for ( int leg_id = 0; leg_id < 4; ++leg_id ) {
    for ( int j = 0; j < 3; ++j, ++i )
      _obs[i] = leg->datas[leg_id].qd[j] * kDofVelScale;
  }
  // [36:48) previous (applied) action.
  for ( std::size_t k = 0; k < kActionDim; ++k, ++i ) _obs[i] = _prev_action[k];

  for ( float& v : _obs ) {
    if ( !std::isfinite( v ) ) v = 0.0f;
    v = std::clamp( v, (float)-kClipObs, (float)kClipObs );
  }
}

void MdlRLPolicy::dispatchAction_( const std::array<float, kActionDim>& action ) {
  std::array<float, kActionDim> clipped;
  for ( std::size_t k = 0; k < kActionDim; ++k ) {
    float v = action[k];
    if ( !std::isfinite( v ) ) v = 0.0f;
    clipped[k] = std::clamp( v, (float)-kClipAction, (float)kClipAction );
  }
  _joint_pd->setPolicyAction( clipped, kActionDim );
  _prev_action = clipped;
  _action = clipped;
  for ( std::size_t k = 0; k < kActionDim; ++k ) _log_action[k] = clipped[k];
}

void MdlRLPolicy::update() {
  if ( !_enabled ) return;
  if ( !_logserver ) _registerLogVars();  // LogServer may appear late
  resolveModules_();
  if ( !_estimator || !_leg_controller || !_joint_pd || !_backend ) return;

  const double t = _mgr->readTime();
  const double dt = CLOCK_TO_SEC( _mgr->getStepPeriod() );
  updateCommands_( dt );

  // Engage sequence: HOLD the measured pose, RAMP targets to the default
  // pose, then run the policy (reference deployment pattern).
  if ( _phase == Phase::kHold ) {
    // action that holds the measured pose under MdlRLJointPD's mapping:
    // q_des = default + scale * action  =>  action = (q - default) / scale.
    const auto& leg = _leg_controller->legController();
    const auto& q_default = _joint_pd->defaultJointPosition();
    const float scale = 0.25f;  // [rl_joint_pd] action_scale (parity pinned)
    for ( int leg_id = 0; leg_id < 4; ++leg_id ) {
      for ( int j = 0; j < 3; ++j ) {
        const int axis = leg_id * 3 + j;
        _hold_action[axis] =
            ( leg->datas[leg_id].q[j] - q_default[axis] ) / scale;
      }
    }
    dispatchAction_( _hold_action );
    _heading_des = _estimator->getCheetahStateEstimate().rpy[2];
    if ( _auto_engage && t - _phase_t0 >= _engage_delay_s ) {
      _phase = Phase::kRamp;
      _phase_t0 = t;
    }
    return;
  }
  if ( _phase == Phase::kRamp ) {
    const double s =
        _engage_ramp_s > 0.0 ? std::clamp( ( t - _phase_t0 ) / _engage_ramp_s,
                                            0.0, 1.0 )
                             : 1.0;
    const double ease = s * s * ( 3.0 - 2.0 * s );
    std::array<float, kActionDim> shaped{};
    for ( std::size_t k = 0; k < kActionDim; ++k )
      shaped[k] = static_cast<float>( ( 1.0 - ease ) * _hold_action[k] );
    dispatchAction_( shaped );
    if ( s >= 1.0 ) {
      _phase = Phase::kPolicy;
      _phase_t0 = t;
      _prev_action.fill( 0.0f );  // reference: prev action starts at zero
      _mgr->message( "MdlRLPolicy: policy engaged at t=%.2f", t );
    }
    return;
  }

  // Policy phase: infer at the training decimation, hold between steps
  // (zero-order hold = the env's decimation semantics).
  if ( _tick_in_policy < _decimation - 1 ) {
    ++_tick_in_policy;
    return;
  }
  _tick_in_policy = 0;

  buildObservation_();
  const int64_t t0 = steadyUs();
  _backend_ok = _backend->forward( _obs.data(), kObsDim, _action.data(),
                                   kActionDim );
  _log_infer_us = static_cast<float>( steadyUs() - t0 );
  if ( !_backend_ok ) {
    // Backend failure: keep the last action (hold), never command garbage.
    return;
  }
  dispatchAction_( _action );
  for ( int k = 0; k < 3; ++k ) _log_cmd[k] = static_cast<float>( _command[k] );
}

}  // namespace quadruped
