/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "modules/MdlGo2Safety.hh"

#include <algorithm>
#include <cmath>

#include "control/ControlMessages.hh"
#include "core/OperatorDeadman.hh"
#include "core/RemoteState.hh"
#include "modules/MdlControlParams.hh"
#include "modules/MdlStateEstimator.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/ModuleManager.hh"

namespace quadruped {

namespace {
// How long the robot must be up before fall detection arms, and how long a
// violation must persist before it latches. Converted to loop ticks in
// init() so neither assumption bakes in 500 Hz.
constexpr int64_t kUprightTimeUs = 500000;
constexpr int64_t kViolTimeUs = 50000;
constexpr double kUprightHeight = 0.17;  // m over the lowest foot
constexpr double kUprightHeightPolicy = 0.12;  // the same while a policy walks
constexpr double kUprightTilt = 0.5;     // rad; "clearly up", below fall_roll
}  // namespace

MdlGo2Safety::MdlGo2Safety()
    : rtcore::Module( GO2SAFETY_NAME, 0, MULTI_USER ) {}

void MdlGo2Safety::init() {
  if ( !_mgr ) return;

  // Tick counts from the real loop period (period is 1 module tick; the
  // manager's step period is the loop rate).
  const double step_us = static_cast<double>( _mgr->getStepPeriod() );
  if ( step_us > 0 ) {
    _upright_need = std::max( 1, static_cast<int>( kUprightTimeUs / step_us ) );
    _viol_need = std::max( 1, static_cast<int>( kViolTimeUs / step_us ) );
  }

  rtcore::ConfigTable safety;
  if ( _mgr->getConfigTable( "go2_safety", safety ) ) {
    _fall_roll = safety.getDouble( "fall_roll", _fall_roll );
    _fall_pitch = safety.getDouble( "fall_pitch", _fall_pitch );
    _fall_height = safety.getDouble( "fall_height", _fall_height );
    _fall_height_policy =
        safety.getDouble( "fall_height_policy", _fall_height_policy );
    _deadman_required = safety.getBool( "deadman_required",
                                        _deadman_required );
  }
  // Inconsistent limits are warned about, never silently clamped: a weird
  // value may be deliberate (the fault-injection tests use one).
  if ( _fall_roll <= 0 || _fall_pitch <= 0 || _fall_height <= 0 ||
       _fall_height >= kUprightHeight || _fall_height_policy <= 0 ||
       _fall_height_policy >= kUprightHeightPolicy ) {
    _mgr->warning( GO2SAFETY_NAME,
                   "[go2_safety] limits look wrong (roll %.2f pitch %.2f "
                   "height %.2f m vs the %.2f m upright bar, policy %.2f m vs "
                   "%.2f m) -- fall detection may never arm or may latch "
                   "immediately",
                   _fall_roll, _fall_pitch, _fall_height, kUprightHeight,
                   _fall_height_policy, kUprightHeightPolicy );
  }
  _mgr->message( "%s: fall limits roll %.2f pitch %.2f height %.2f m (policy "
                 "%.2f m), deadman %s; fall detection arms once the robot is "
                 "upright",
                 GO2SAFETY_NAME, _fall_roll, _fall_pitch, _fall_height,
                 _fall_height_policy, _deadman_required ? "required" : "off" );
}

void MdlGo2Safety::uninit() {
  _latch = nullptr;
  _estimator = nullptr;
  _control_params = nullptr;
  _remote = nullptr;
  _operator = nullptr;
}

void MdlGo2Safety::activate() {
  resolveModules_();
  // Fresh activation: the robot may be anywhere, so re-arm the detector.
  _armed = false;
  _upright_ticks = 0;
  _fall_warned = false;
  _deadman_warned = false;
}

void MdlGo2Safety::deactivate() {}

void MdlGo2Safety::resolveModules_() {
  if ( !_mgr ) return;
  if ( !_latch ) {
    _latch = dynamic_cast<EstopLatch*>(
        _mgr->findModule( "MdlUnitreeDriver", 0 ) );
  }
  if ( !_estimator ) {
    _estimator = dynamic_cast<MdlStateEstimator*>(
        _mgr->findModule( "MdlStateEstimator", 0 ) );
  }
  if ( !_control_params ) {
    _control_params = dynamic_cast<MdlControlParams*>(
        _mgr->findModule( "MdlControlParams", 0 ) );
  }
  if ( !_remote ) {
    if ( auto* m = _mgr->findModule( "MdlUnitreeDriver", 0 ) ) {
      _remote = dynamic_cast<RemoteStateProvider*>( m );
    }
  }
  if ( !_operator ) {
    if ( auto* m = _mgr->findModule( "MdlOperatorInput", 0 ) ) {
      _operator = dynamic_cast<OperatorDeadmanProvider*>( m );
    }
  }
}

void MdlGo2Safety::update() {
  if ( !_latch || !_estimator ) {
    // One retry for bring-up ordering, then give up: a backend without an
    // estop latch (path A/sim) must not walk the module list every tick.
    if ( _resolve_retry_done ) return;
    _resolve_retry_done = true;
    resolveModules_();
    if ( !_latch || !_estimator ) return;
  }

  RemoteState remote{};
  if ( _remote ) _remote->getRemoteState( remote );
  const ControlMode mode =
      _control_params
          ? toControlMode( _control_params->controlParams()->control_mode )
          : ControlMode::kInvalid;
  const bool passive = mode == ControlMode::kPassive;

  // Deadman (plan §6.2): with deadman_required, a non-passive mode needs a
  // live remote with the operator's R1 held -- losing the remote counts as
  // releasing it (a frozen transmitter repeating its last frame is
  // indistinguishable at this level; see the audit). Passive mode is
  // already damping and needs no deadman.
  // With the operator input enabled (F710 over the snapshot), the operator's
  // own deadman is the source: that operator holds no Unitree remote. A stale
  // or missing operator link reads as released.
  const bool use_operator = _operator && _operator->operatorDeadmanActive();
  const bool deadman_held =
      use_operator ? _operator->operatorDeadmanHeld()
                   : ( remote.fresh && ( remote.buttons & kRemoteBtnR1 ) );
  if ( _deadman_required && !passive && !deadman_held ) {
    if ( ++_deadman_ticks >= _viol_need ) {
      _latch->latchEstop( estop::kRemote );  // latch first, log second
      if ( !_deadman_warned ) {
        _deadman_warned = true;
        _mgr->warning( GO2SAFETY_NAME,
                       "deadman violated (non-passive mode needs a live "
                       "remote with R1 held); latching estop -> damping" );
      }
    }
  } else {
    _deadman_ticks = 0;
    _deadman_warned = false;  // a later violation must warn again
  }

  const auto& est = _estimator->getCheetahStateEstimate();
  const double roll = est.rpy[0];
  const double pitch = est.rpy[1];
  // Not the estimated height: while a policy walks no gait schedule tells the
  // filter which feet stand, and without the contact observer it drifts.
  const double height = _estimator->heightOverFeet();
  // A policy walks with the trunk much lower than the other gaits.
  const bool policy = mode == ControlMode::kRlLocomotion;
  const double upright_height = policy ? kUprightHeightPolicy : kUprightHeight;
  const double fall_height = policy ? _fall_height_policy : _fall_height;
  // A NaN/diverged estimate is a fall, not a pass: every comparison below
  // would fail open exactly when the robot is most likely down.
  const bool finite = std::isfinite( roll ) && std::isfinite( pitch ) &&
                      std::isfinite( height ) && est.position.allFinite() &&
                      est.vBody.allFinite();

  if ( !_armed ) {
    // The bring-up pose is lying down -- arming on it would latch a healthy
    // start-up. The counter is leaky (brief dips cost progress instead of
    // restarting it) so the gait bob of the RL posture cannot keep the gate
    // disarmed forever.
    const bool upright = _estimator->hasEstimate() && finite &&
                         height > upright_height &&
                         std::fabs( roll ) < kUprightTilt &&
                         std::fabs( pitch ) < kUprightTilt;
    _upright_ticks += upright ? 1 : -1;
    if ( _upright_ticks < 0 ) _upright_ticks = 0;
    if ( _upright_ticks >= _upright_need ) {
      _armed = true;
      _mgr->message( "%s: robot upright; fall detection armed",
                     GO2SAFETY_NAME );
    }
    // A robot whose state is unknown must not stand up.
    if ( finite ) {
      _fall_ticks = 0;
      return;
    }
  }

  // In passive mode the robot is damped by definition -- a slump is not a
  // fall, and latching on one would leave the run un-restartable.
  if ( passive ) {
    _fall_ticks = 0;
    return;
  }

  if ( !finite || std::fabs( roll ) > _fall_roll ||
       std::fabs( pitch ) > _fall_pitch || height < fall_height ) {
    if ( ++_fall_ticks >= _viol_need ) {
      _latch->latchEstop( estop::kFall );  // latch first, log second
      if ( !_fall_warned ) {
        _fall_warned = true;
        _mgr->warning( GO2SAFETY_NAME,
                       "fall detected (roll %.2f pitch %.2f height %.2f m vs "
                       "limits %.2f/%.2f/%.2f); latching estop -> damping",
                       roll, pitch, height, _fall_roll, _fall_pitch,
                       fall_height );
      }
    }
  } else {
    _fall_ticks = 0;
    _fall_warned = false;  // a later violation must warn again
  }
}

}  // namespace quadruped
