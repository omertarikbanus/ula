/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#include "MdlUnitreeDriver.hh"

#include <chrono>
#include <cmath>
#include <cstring>

#include <unitree/dds_wrapper/common/crc.h>
#include <unitree/dds_wrapper/common/unitree_joystick.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

#include "core/LogVars.hh"
#include "core/ThreadScheduling.hh"
#include "rtcore/ConfigTable.hh"
#include "rtcore/LogServer.hh"
#include "rtcore/ModuleManager.hh"

using unitree_go::msg::dds_::LowCmd_;
using unitree_go::msg::dds_::LowState_;

namespace {
// Module name for manager messages and the log-variable prefix (the prefix
// is part of the logged variable names and must match the vars lists in the
// robot configs).
constexpr const char* kModuleName = "MdlUnitreeDriver";
constexpr int kStateWaitTimeoutS = 5;  // refuse to run blind
constexpr int kMotionReleaseAttempts = 5;
// Stall monitor: 1 ms poll, damping re-published every ~2 ms while stalled.
constexpr int kMonitorPollMs = 1;
constexpr int64_t kMonitorDampIntervalUs = 2000;
// Bring-up keep-alive (activate() -> first update()): a slow damping stream
// so the firmware lowcmd watchdog never times out while the module manager
// finishes bring-up. Well inside the ~500 ms the firmware tolerates.
constexpr int64_t kKeepAliveIntervalUs = 100000;
// SDK lost-wakeup recovery: rt/lowstate silent for this long while the
// process is alive means the dispatch thread is wedged (see the
// _dead_subscribers comment in the header). Re-subscribe at most this
// often, and at most this many times per run.
constexpr int64_t kResubscribeAfterUs = 100000;
constexpr int64_t kResubscribeCooldownUs = 500000;
constexpr int kMaxResubscribes = 10;
// tanh smoothing width for the Coulomb friction term (rad/s): a hard
// sign(qd) chatters at rest and excites limit cycles.
constexpr double kFrictionSlope = 0.1;

// True if every number of the frame that the controller reads is finite.
bool finiteFrame( const LowState_& state ) {
  bool finite = true;
  for ( const int index : quadcontrol::unitree::kMotorIndex ) {
    const auto& motor = state.motor_state()[index];
    finite = finite && std::isfinite( motor.q() ) &&
             std::isfinite( motor.dq() ) && std::isfinite( motor.tau_est() );
  }
  const auto& imu = state.imu_state();
  for ( const float x : imu.quaternion() ) finite = finite && std::isfinite( x );
  for ( const float x : imu.gyroscope() ) finite = finite && std::isfinite( x );
  for ( const float x : imu.accelerometer() ) finite = finite && std::isfinite( x );
  return finite;
}
}  // namespace

MdlUnitreeDriver::MdlUnitreeDriver()
    : rtcore::Module( "MdlUnitreeDriver", 0, SINGLE_USER ) {}

MdlUnitreeDriver::~MdlUnitreeDriver() {
  // Idempotent: uninit() normally stopped it already.
  stopMonitor_();
}

int64_t MdlUnitreeDriver::steadyClockUs() {
  static const std::chrono::time_point<std::chrono::steady_clock> epoch =
      std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - epoch )
      .count();
}

// ---------------------------------------------------------------- config

bool MdlUnitreeDriver::readConfig_() {
  const rtcore::ConfigTable* root = _mgr->getConfigRoot();
  if ( root == nullptr ) return false;

  rtcore::ConfigTable cfg( root, "unitree_sdk2" );
  if ( !cfg.isValid() ) {
    _mgr->warning( kModuleName,
                   "No [unitree_sdk2] table; using defaults" );
  } else {
    _domain_id = static_cast<int>( cfg.getInt( "domain_id", _domain_id ) );
    _network_interface = cfg.getString( "network_interface",
                                        _network_interface );
    _lowcmd_topic = cfg.getString( "lowcmd_topic", _lowcmd_topic );
    _lowstate_topic = cfg.getString( "lowstate_topic", _lowstate_topic );
    _motor_cmd_mode = static_cast<uint8_t>(
        cfg.getInt( "motor_cmd_mode", _motor_cmd_mode ) );
    _release_motion_service =
        cfg.getBool( "release_motion_service", _release_motion_service );
    _state_timeout_us = static_cast<int64_t>(
        cfg.getDouble( "state_timeout_us", (double)_state_timeout_us ) );
    _stall_timeout_us = static_cast<int64_t>(
        cfg.getDouble( "stall_timeout_us", (double)_stall_timeout_us ) );
    _remote_timeout_us = static_cast<int64_t>(
        cfg.getDouble( "remote_timeout_us", (double)_remote_timeout_us ) );
    _kd_damp = cfg.getDouble( "kd_damp", _kd_damp );
    _min_soc = static_cast<int>( cfg.getInt( "min_soc", _min_soc ) );
    _joint_friction_tau =
        cfg.getDouble( "joint_friction_tau", _joint_friction_tau );
    _joint_friction_damping = cfg.getDouble( "joint_friction_damping",
                                             _joint_friction_damping );

    rtcore::ConfigArray signs( &cfg, "joint_signs" );
    if ( signs.isValid() ) {
      for ( int i = 0; i < quadcontrol::unitree::kNumAxes; ++i )
        _wire.signs[i] = signs.getDoubleAt(
            i, quadcontrol::unitree::kDefaultAxisSigns[i] );
    }
    rtcore::ConfigArray offsets( &cfg, "joint_offsets" );
    if ( offsets.isValid() ) {
      for ( int i = 0; i < quadcontrol::unitree::kNumAxes; ++i )
        _wire.offsets[i] = offsets.getDoubleAt( i, 0.0 );
    }
    _wire.limit_margin = cfg.getDouble( "joint_limit_margin",
                                        _wire.limit_margin );
  }

  // Torque limits come from [control_parameters] max_torque only -- the same
  // source of truth test_parameter_parity.py pins. Never duplicated here.
  rtcore::ConfigTable control( root, "control_parameters" );
  if ( control.isValid() ) {
    rtcore::ConfigArray max_tau( &control, "max_torque" );
    if ( max_tau.isValid() ) {
      for ( int j = 0; j < 3; ++j )
        _wire.max_torque[j] = max_tau.getDoubleAt( j, _wire.max_torque[j] );
    }
  }
  return true;
}

// ------------------------------------------------------------- lifecycle

void MdlUnitreeDriver::init() {
  if ( !readConfig_() ) {
    _mgr->fatalError( kModuleName,
                      "Missing or invalid [unitree_sdk2] configuration" );
    return;
  }

  _mgr->message( "MdlUnitreeDriver: DDS domain %d on interface '%s'",
                 _domain_id, _network_interface.c_str() );

  unitree::robot::ChannelFactory::Instance()->Init(
      _domain_id, _network_interface );

  _subscriber = makeSubscriber_();

  _publisher =
      std::make_shared<unitree::robot::ChannelPublisher<LowCmd_>>(
          _lowcmd_topic );
  _publisher->InitChannel();

  initLowCmdFrame_( _lowcmd );

  if ( _release_motion_service ) {
    // Refuse to control blind, and check the battery while the on-board
    // motion service still publishes states.
    waitForFreshState_();
    checkBattery_();
    releaseMotionService_();
  }

  // One damping frame immediately: until the module loop starts, the robot
  // must not sit on a stale or zero command.
  publishDampingFrames( 1 );

  // Independent stall monitor: everything above is bring-up, so start it only
  // now. It is armed in activate(), when the module loop starts calling us.
  _monitor_run = true;
  _monitor_thread = std::thread( [this]() { monitorLoop_(); } );
}

void MdlUnitreeDriver::uninit() {
  stopMonitor_();

  // Intentionally leak the DDS channels: CycloneDDS-CXX 0.10.2 has a
  // destruction race (EntityDelegate::prevent_callbacks assert) when a
  // channel with a live listener is destroyed while a callback is in
  // flight. The SDK's own examples never tear down either; this is a
  // shutdown path in a process about to exit, so the OS reclaims them. The
  // damping frames are published before we get here.
}

void MdlUnitreeDriver::activate() {
  registerLogVars_();
  publishDampingFrames( 1 );
  // Zero the update stamp so the first update() of this activation arms the
  // stall monitor. Between activate() and the loop actually starting, the
  // module manager may still be bringing up the rest of the stack (the RL
  // policy load alone takes tens of ms) -- that bring-up gap is not a
  // control stall and must not latch the estop.
  _last_update_us = 0;
}

void MdlUnitreeDriver::deactivate() {
  // The shutdown damping burst (cleanupHardware) covers the idle window; the
  // monitor must not latch spurious estops on every normal shutdown.
  _monitor_armed = false;
  unregisterLogVars_();
  // Short damping burst; cleanupHardware() performs the long one.
  publishDampingFrames( 5 );
}

// -------------------------------------------------------------- watchdogs

// stateFresh() and clearLatchedEstop() are driver API for the operator
// re-arm (audit blocker B5), not yet called in-tree; latchEstop() is called
// by MdlGo2Safety (fall/deadman).

bool MdlUnitreeDriver::stateFresh() const {
  return stateAgeUs() < _state_timeout_us;
}

int64_t MdlUnitreeDriver::stateAgeUs() const {
  std::lock_guard<std::mutex> lock( _state_mutex );
  if ( !_state_ever_received ) return INT64_MAX;
  return steadyClockUs() - _state_stamp_us;
}

void MdlUnitreeDriver::latchEstop( uint32_t flags ) {
  _estop_flags.fetch_or( flags );
}

void MdlUnitreeDriver::clearLatchedEstop() {
  // Operator re-arm (B5): clears every latched bit -- remote/deadman,
  // overrun and fall -- and re-arms the staleness latch so a persistent
  // condition re-latches on the next tick. fetch_and: a plain
  // load/modify/store could drop a bit latched concurrently by the monitor
  // thread; the streak counter is atomic for the same reason.
  _estop_flags.fetch_and( ~(uint32_t)( kEstopRemote | kEstopOverrun |
                                       kEstopFall | kEstopStateStale ) );
  _state_stale_latched = false;
  _overrun_streak = 0;
}

void MdlUnitreeDriver::update() {
  namespace cu = quadcontrol::unitree;
  const int64_t now = steadyClockUs();

  // This module is activated during initHardware(), before the LogServer
  // module exists, so the activate()-time registration found nothing.
  // Retry here: the LogServer is up by the first update, and
  // registerLogVars_() is idempotent.
  if ( !_logserver ) registerLogVars_();
  const int64_t last_update_us = _last_update_us.load();
  const int64_t gap_us = last_update_us != 0 ? now - last_update_us : 0;
  const double period_us = static_cast<double>( _mgr->getStepPeriod() );

  // First update() of an activation: the module loop is provably running,
  // so the stall monitor arms from here on. Freezes after this point are
  // real control stalls; the bring-up gap before it is not (see activate()).
  if ( last_update_us == 0 ) _monitor_armed = true;

  // Loop-overrun watchdog: the update spacing must track the step period.
  // The monitor thread is what actually protects against a single long stall
  // -- this streak watchdog is frozen with the loop while one is in progress
  // and only catches repeated moderate overruns afterwards.
  const bool overran = last_update_us != 0 && gap_us > 1.5 * period_us;
  if ( overran )
    ++_overrun_streak;
  else
    _overrun_streak = 0;
  if ( _overrun_streak > 10 ) _estop_flags |= kEstopOverrun;
  _last_update_us = now;

  // The monitor latches kEstopOverrun and counts one episode per stall;
  // warn on the first update() after each new episode (main thread only).
  const uint32_t stall_events = _stall_events.load();
  if ( stall_events != _seen_stall_events ) {
    _seen_stall_events = stall_events;
    _mgr->warning( kModuleName,
                   "Module loop stalled %.1f ms; monitor force-damped "
                   "(stall episode %u)",
                   (double)gap_us * 1e-3, (unsigned)stall_events );
  }

  // Same for the SDK lost-wakeup recovery: the monitor thread re-subscribed
  // rt/lowstate because the dispatch thread had wedged.
  const uint32_t resubscribes = _resubscribe_count.load();
  if ( resubscribes != _seen_resubscribe_count ) {
    _seen_resubscribe_count = resubscribes;
    _mgr->warning( kModuleName,
                   "rt/lowstate dispatch froze (unitree_sdk2 lost-wakeup); "
                   "re-subscribed, recovery %u",
                   (unsigned)resubscribes );
  }

  if ( _bad_frame.load() && !_bad_frame_warned ) {
    _bad_frame_warned = true;
    _mgr->warning( kModuleName,
                   "dropped a rt/lowstate frame with a number that is not "
                   "finite; there is no warning for further ones" );
  }

  // State staleness (B5) and remote e-stop. Semantics live with
  // kEstopStateStale in the header.
  quadruped::RemoteState remote;
  getRemoteState( remote );
  const int64_t age = stateAgeUs();
  if ( age > _state_timeout_us ) {
    if ( _state_ever_received.load() ) _state_stale_latched = true;
    _estop_flags |= kEstopStateStale;
  } else if ( !_state_stale_latched.load() ) {
    _estop_flags &= ~(uint32_t)kEstopStateStale;
  }
  if ( remote.fresh &&
       ( remote.buttons & ( quadruped::kRemoteBtnL2 |
                            quadruped::kRemoteBtnB ) ) ==
           ( quadruped::kRemoteBtnL2 | quadruped::kRemoteBtnB ) ) {
    _estop_flags |= kEstopRemote;
  }

  assembleAndPublish_();

  // Health/logging. Log buffers are written from this (module) thread only,
  // per the LogServer convention -- including joint_pos, which snapshots the
  // decoded state here rather than in the DDS callback.
  {
    std::lock_guard<std::mutex> lock( _state_mutex );
    for ( int axis = 0; axis < cu::kNumAxes; ++axis )
      _log_ctrl_q[axis] = static_cast<float>( _axis_state[axis].pos );
  }
  _log_state_age_us = age == INT64_MAX ? -1.0 : static_cast<double>( age );
  _log_estop_flags = static_cast<int>( _estop_flags.load() );
  _log_remote_buttons = static_cast<int>( remote.buttons );
  // Overrun observability: live counts for the current window. A stall shows
  // up here as lowcmd_hz diving while max_gap_ms spikes.
  if ( overran ) ++_log_overrun_count;
  {
    const double gap_ms = static_cast<double>( gap_us ) * 1e-3;
    if ( gap_ms > _log_max_gap_ms ) _log_max_gap_ms = gap_ms;
  }
  if ( _publish_window_start_us == 0 ) _publish_window_start_us = now;
  const double window_s =
      static_cast<double>( now - _publish_window_start_us ) * 1e-6;
  if ( window_s >= 1.0 ) {
    _log_lowcmd_hz = static_cast<double>( _publish_count ) / window_s;
    _publish_count = 0;
    _publish_window_start_us = now;
    _log_overrun_count = 0;
    _log_max_gap_ms = 0.0;
  }
}

// ------------------------------------------------------------ DDS receive

void MdlUnitreeDriver::lowStateHandler_( const void* message ) {
  // DDS thread: check, copy, stamp, decode. Never compute here, never keep the
  // pointer (the buffer is only valid during the callback).
  const auto& state = *(const LowState_*)message;
  // Many modules remember what they read, so such a number would stay in them.
  // If the bad frames go on, the state gets stale and the robot is damped.
  if ( !finiteFrame( state ) ) {
    _bad_frame = true;
    return;
  }
  std::lock_guard<std::mutex> lock( _state_mutex );
  _lowstate = state;
  _state_stamp_us = steadyClockUs();
  _state_ever_received = true;
  decodeSnapshotLocked_();
}

void MdlUnitreeDriver::decodeSnapshotLocked_() {
  namespace cu = quadcontrol::unitree;
  for ( int axis = 0; axis < cu::kNumAxes; ++axis ) {
    const auto& ms = _lowstate.motor_state()[cu::kMotorIndex[axis]];
    MotorHW::state_t st;
    cu::decodeAxisWire( axis, ms.q(), ms.dq(), ms.tau_est(), _wire, st );
    st.t = static_cast<double>( _state_stamp_us );
    st.temp = static_cast<double>( ms.temperature() );
    _axis_state[axis] = st;
    _axis_wire_mode[axis] = ms.mode();
  }

  const auto& imu = _lowstate.imu_state();
  _imu.t = static_cast<double>( _state_stamp_us );
  for ( int i = 0; i < 4; ++i ) _imu.q.v[i] = imu.quaternion()[i];  // w,x,y,z
  for ( int i = 0; i < 3; ++i ) {
    _imu.gyro.v[i] = imu.gyroscope()[i];
    _imu.acc.v[i] = imu.accelerometer()[i];
    _imu.mag.v[i] = 0.0;  // Go2 has no magnetometer
  }
  for ( int i = 0; i < 3; ++i ) _imu.rpy[i] = imu.rpy()[i];

  // Wireless remote: 40 raw bytes, non-obvious axis order
  // (head, btn, lx, rx, ry, L2, ly) per unitree_joystick.hpp.
  const auto& bytes = _lowstate.wireless_remote();
  bool all_zero = true;
  for ( int i = 0; i < 40; ++i ) {
    if ( bytes[i] != 0 ) {
      all_zero = false;
      break;
    }
  }
  if ( !all_zero ) {
    unitree::common::REMOTE_DATA_RX rx;
    std::memcpy( &rx, &bytes[0], sizeof( rx ) );
    _remote.buttons = rx.RF_RX.btn.value;
    _remote.lx = rx.RF_RX.lx;
    _remote.ly = rx.RF_RX.ly;
    _remote.rx = rx.RF_RX.rx;
    _remote.ry = rx.RF_RX.ry;
    _remote.l2 = rx.RF_RX.L2;
    _remote_stamp_us = _state_stamp_us;
    // NOTE: driver-epoch seconds (steady clock), not the manager timebase
    // RemoteState::t documents -- no in-tree consumer reads .t; freshness is
    // carried by getRemoteState()'s out.fresh from _remote_stamp_us.
    _remote.t = static_cast<double>( _state_stamp_us ) * 1e-6;
  }
}

// ------------------------------------------------------------ DDS publish

void MdlUnitreeDriver::initLowCmdFrame_( LowCmd_& frame ) {
  namespace cu = quadcontrol::unitree;
  frame.head()[0] = 0xFE;
  frame.head()[1] = 0xEF;
  frame.level_flag() = 0xFF;  // LOWLEVEL
  frame.gpio() = 0;
  for ( int i = 0; i < 20; ++i ) {
    // All 20 slots must be well-formed; indices 12..19 are unused on Go2.
    auto& mc = frame.motor_cmd()[i];
    mc.mode() = _motor_cmd_mode;
    mc.q() = static_cast<float>( cu::kPosStopF );
    mc.dq() = static_cast<float>( cu::kVelStopF );
    mc.kp() = 0.0f;
    mc.kd() = 0.0f;
    mc.tau() = 0.0f;
  }
}

void MdlUnitreeDriver::writeDampSlots_(
    LowCmd_& frame, const quadcontrol::unitree::AxisWireCommand& damp ) {
  namespace cu = quadcontrol::unitree;
  const uint8_t mode = _servo_enabled.load() ? _motor_cmd_mode : 0x00;
  for ( int axis = 0; axis < cu::kNumAxes; ++axis ) {
    auto& mc = frame.motor_cmd()[cu::kMotorIndex[axis]];
    mc.mode() = mode;
    mc.q() = damp.q;
    mc.dq() = damp.dq;
    mc.kp() = damp.kp;
    mc.kd() = damp.kd;
    mc.tau() = damp.tau;
  }
}

void MdlUnitreeDriver::publishDampFrame_() {
  // Monitor thread only. The mode is refreshed per publish (servo state can
  // flip); q/dq/kp/kd/tau were fixed by buildDampFrame_().
  namespace cu = quadcontrol::unitree;
  const uint8_t mode = _servo_enabled.load() ? _motor_cmd_mode : 0x00;
  for ( int axis = 0; axis < cu::kNumAxes; ++axis )
    _damp_frame.motor_cmd()[cu::kMotorIndex[axis]].mode() = mode;
  _damp_frame.crc() =
      crc32_core( (uint32_t*)&_damp_frame, ( sizeof( LowCmd_ ) >> 2 ) - 1 );
  if ( _publisher ) {
    std::lock_guard<std::mutex> lock( _publish_mutex );
    _publisher->Write( _damp_frame );
  }
}

void MdlUnitreeDriver::publishFrame_() {
  _lowcmd.crc() = crc32_core(
      (uint32_t*)&_lowcmd, ( sizeof( LowCmd_ ) >> 2 ) - 1 );
  if ( _publisher ) {
    // Only Write() is serialized with the monitor thread; the CRC above and
    // the publish counter below are main-thread state.
    std::lock_guard<std::mutex> lock( _publish_mutex );
    _publisher->Write( _lowcmd );
  }
  ++_publish_count;
}

void MdlUnitreeDriver::assembleAndPublish_() {
  namespace cu = quadcontrol::unitree;

  const bool estop = _estop_flags.load() != 0;

  // Snapshot of the freshest measurements for the wire-side torque clamp.
  std::array<MotorHW::state_t, cu::kNumAxes> measured;
  {
    std::lock_guard<std::mutex> lock( _state_mutex );
    measured = _axis_state;
  }

  int any_clamp = 0;
  int any_damped = estop ? 1 : 0;
  for ( int axis = 0; axis < cu::kNumAxes; ++axis ) {
    cu::AxisWireCommand wire;
    bool ok = false;
    if ( !estop ) {
      MotorHW::cmd_t cmd = _axis_cmd[axis];
      // The controller sends all zeros in passive mode and when a number was
      // not finite. Damp the joint then; it must not swing free.
      const bool commanded = cmd.kp != 0.0 || cmd.kd != 0.0 || cmd.tau != 0.0;
      // Joint-friction feedforward (B8): the Go2 actuators carry Coulomb +
      // viscous friction (Unitree's model: 0.2 Nm / 0.1 Nm s/rad) that the
      // controller does not model. Uncompensated, the MIT-mode trot sags
      // into a crouch (z~0.15 m against a 0.32 m command). The plant's
      // friction acts on the wire-side joint, so the compensation must be
      // computed in the wire frame from the measured velocity and mapped
      // back through the axis sign: tau_wire = sign*tau_ctrl means
      // tau_ctrl += sign * f(sign*qd_ctrl).
      if ( _joint_friction_tau > 0.0 || _joint_friction_damping > 0.0 ) {
        const double sign = _wire.signs[axis];
        const double qd_wire = sign * measured[axis].vel;
        const double f_wire =
            _joint_friction_tau * std::tanh( qd_wire / kFrictionSlope ) +
            _joint_friction_damping * qd_wire;
        cmd.tau += sign * f_wire;
      }
      ok = commanded &&
           cu::encodeAxisWire( axis, cmd, _axis_enabled[axis],
                               measured[axis].pos, measured[axis].vel,
                               _kd_damp, _wire, wire );
    }
    if ( !ok ) {
      wire = cu::dampingWireCommand( _kd_damp );
      any_damped = 1;
    }
    any_clamp |= wire.clamped;

    auto& mc = _lowcmd.motor_cmd()[cu::kMotorIndex[axis]];
    mc.mode() = _servo_enabled.load() ? _motor_cmd_mode : 0x00;
    mc.q() = wire.q;
    mc.dq() = wire.dq;
    mc.kp() = wire.kp;
    mc.kd() = wire.kd;
    mc.tau() = wire.tau;
    _log_wire_tau[axis] = wire.tau;
    _log_wire_q[axis] = wire.q;
    _log_wire_dq[axis] = wire.dq;
    _log_wire_kp[axis] = wire.kp;
    _log_wire_kd[axis] = wire.kd;
  }
  _log_wire_clamp = any_clamp;
  _log_wire_damping = any_damped;

  publishFrame_();
}

void MdlUnitreeDriver::publishDampingFrames( int count ) {
  namespace cu = quadcontrol::unitree;
  const cu::AxisWireCommand damp = cu::dampingWireCommand( _kd_damp );
  for ( int n = 0; n < count; ++n ) {
    writeDampSlots_( _lowcmd, damp );
    publishFrame_();
    if ( n + 1 < count )
      std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
  }
}

// ---------------------------------------------------------- stall monitor

void MdlUnitreeDriver::buildDampFrame_() {
  // Monitor-thread builder: the skeleton plus the damping command on all
  // 12 axes. _kd_damp/_motor_cmd_mode are fixed after init(); only mode()
  // is refreshed per publish (servo switch).
  namespace cu = quadcontrol::unitree;
  initLowCmdFrame_( _damp_frame );
  writeDampSlots_( _damp_frame, cu::dampingWireCommand( _kd_damp ) );
}

void MdlUnitreeDriver::monitorLoop_() {
  // Independent of the module loop: while update() is frozen this thread keeps
  // a damping command stream alive on rt/lowcmd. It owns _damp_frame and never
  // touches _lowcmd or _publish_count (lowcmd_hz must keep reporting the main
  // loop's rate -- its dive toward 0 is the diagnostic signal).
  //
  // Demote the inherited FIFO-98/control-cpuset scheduling (see
  // core/ThreadScheduling.hh): a priority-98 monitor on the control CPUs
  // could preempt the DDS callbacks and starve the safety net it exists to
  // provide.
  if ( !quadruped::unpinCurrentThreadToAllCpus() )
    _mgr->warning( kModuleName, "monitor: could not un-pin CPU affinity" );
  if ( !quadruped::setCurrentThreadNormalScheduler() )
    _mgr->warning( kModuleName, "monitor: could not demote to SCHED_OTHER" );

  buildDampFrame_();

  bool stalled = false;
  int64_t last_damp_us = 0;
  while ( _monitor_run.load() ) {
    const int64_t now = steadyClockUs();
    const int64_t last = _last_update_us.load();
    const bool armed = _monitor_armed.load();
    const bool is_stalled = armed && _servo_enabled.load() && last != 0 &&
                            ( now - last ) > _stall_timeout_us;

    // One publish interval drives both streams: fast damping while the
    // module loop is stalled, or -- only before the first update() arms
    // the monitor -- the slow bring-up keep-alive (the lowcmd stream is
    // the firmware keep-alive and must not depend on the control loop; the
    // monitor starts after the motion service is released, so publishing
    // is safe).
    int64_t interval_us = 0;
    if ( is_stalled ) {
      interval_us = kMonitorDampIntervalUs;
      if ( !stalled ) {
        // New stall episode: latch the estop (assembleAndPublish_ keeps
        // damping after resume) and count it for the main thread's warning.
        stalled = true;
        ++_stall_events;
        _estop_flags |= kEstopOverrun;
        last_damp_us = now - interval_us;  // publish on this pass
      }
    } else {
      stalled = false;  // main loop resumed: episode over, go quiet
      if ( !armed && _servo_enabled.load() ) interval_us = kKeepAliveIntervalUs;
    }
    if ( interval_us != 0 && now - last_damp_us >= interval_us ) {
      publishDampFrame_();
      last_damp_us = now;
    }

    // SDK lost-wakeup recovery: rt/lowstate went silent while this process
    // is alive and had received state before. The estop above has already
    // damped the robot; this rebuilds the (wedged) subscription so control
    // can resume instead of freezing for the rest of the run. Gated on the
    // monitor being armed: during bring-up and shutdown the subscription
    // must not churn.
    if ( _monitor_armed.load() && _state_ever_received.load() &&
         _resubscribe_count.load() < (uint32_t)kMaxResubscribes &&
         now - _last_resubscribe_us > kResubscribeCooldownUs ) {
      const int64_t age = stateAgeUs();
      if ( age != INT64_MAX && age > kResubscribeAfterUs ) {
        _last_resubscribe_us = now;
        resubscribeLowState_();
      }
    }
    std::this_thread::sleep_for( std::chrono::milliseconds( kMonitorPollMs ) );
  }
}

std::shared_ptr<unitree::robot::ChannelSubscriber<LowState_>>
MdlUnitreeDriver::makeSubscriber_() {
  // One place for the topic, handler and queue depth: the SDK dispatch
  // thread that can wedge (see the _dead_subscribers comment in the header)
  // hangs off exactly this construction.
  auto sub = std::make_shared<unitree::robot::ChannelSubscriber<LowState_>>(
      _lowstate_topic );
  sub->InitChannel(
      [this]( const void* msg ) { lowStateHandler_( msg ); },
      /*queuelen=*/1 );
  return sub;
}

void MdlUnitreeDriver::resubscribeLowState_() {
  // Monitor thread only. A fresh channel gets a fresh dispatch thread; the
  // wedged one is parked in _dead_subscribers (never destroyed, see header).
  // Build and verify the replacement FIRST: if channel creation throws
  // (the SDK raises on transport errors) the old subscription survives and
  // only then is retired -- a failed attempt must not cost us the current
  // channel or double-park it in the graveyard.
  if ( !_subscriber ) return;
  std::shared_ptr<unitree::robot::ChannelSubscriber<LowState_>> fresh;
  try {
    fresh = makeSubscriber_();
  } catch ( const std::exception& e ) {
    _mgr->warning( kModuleName,
                   "lowstate re-subscribe failed (%s); keeping the current "
                   "channel",
                   e.what() );
    return;
  } catch ( ... ) {
    _mgr->warning( kModuleName,
                   "lowstate re-subscribe failed (unknown error); keeping "
                   "the current channel" );
    return;
  }
  _dead_subscribers.push_back( _subscriber );
  _subscriber = fresh;
  _resubscribe_count.fetch_add( 1 );
}

void MdlUnitreeDriver::stopMonitor_() {
  // Idempotent: uninit() and the destructor both call this.
  if ( !_monitor_run.exchange( false ) ) return;
  if ( _monitor_thread.joinable() ) _monitor_thread.join();
  _monitor_armed = false;
}

// ------------------------------------------------- bring-up (real robot)

void MdlUnitreeDriver::waitForFreshState_() {
  const int64_t start = steadyClockUs();
  while ( steadyClockUs() - start <
          static_cast<int64_t>( kStateWaitTimeoutS ) * 1000000 ) {
    {
      std::lock_guard<std::mutex> lock( _state_mutex );
      if ( _state_ever_received ) return;
    }
    std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
  }
  _mgr->fatalError( kModuleName,
                    "No rt/lowstate received within %d s -- refusing to "
                    "control blind. Check domain_id/network_interface.",
                    kStateWaitTimeoutS );
}

void MdlUnitreeDriver::checkBattery_() {
  uint8_t soc = 0;
  {
    std::lock_guard<std::mutex> lock( _state_mutex );
    soc = _lowstate.bms_state().soc();
  }
  if ( soc > 0 && soc < (uint8_t)_min_soc ) {
    _mgr->fatalError( kModuleName,
                      "Battery SoC %d%% below minimum %d%%", (int)soc,
                      _min_soc );
  }
  _mgr->message( "MdlUnitreeDriver: battery SoC %d%%", (int)soc );
}

void MdlUnitreeDriver::releaseMotionService_() {
  // The on-board motion controller also drives rt/lowcmd; it must be
  // released before our stream starts, or the two fight (go2_stand_example
  // pattern). The robot goes slack at release -- it must be lying down.
  _mgr->message( "MdlUnitreeDriver: releasing on-board motion service" );
  unitree::robot::b2::MotionSwitcherClient msc;
  msc.SetTimeout( 10.0f );
  msc.Init();

  std::string form, name;
  for ( int attempt = 0; attempt < kMotionReleaseAttempts; ++attempt ) {
    // The RPC itself can fail (timeout, no service): its return code must
    // gate the verdict. A failed CheckMode leaves name empty, which must
    // NOT be read as "released" -- otherwise we would start publishing
    // rt/lowcmd while the on-board controller still owns the motors.
    const int32_t checked = msc.CheckMode( form, name );
    if ( checked == 0 && name.empty() ) {
      _mgr->message( "MdlUnitreeDriver: motion service released" );
      return;
    }
    if ( checked != 0 ) {
      _mgr->warning( kModuleName,
                     "CheckMode failed (ret %d), attempt %d/%d", (int)checked,
                     attempt + 1, kMotionReleaseAttempts );
    } else {
      _mgr->message( "MdlUnitreeDriver: motion service '%s' (form '%s') "
                     "still active; releasing",
                     name.c_str(), form.c_str() );
    }
    const int32_t released = msc.ReleaseMode();
    if ( released != 0 ) {
      _mgr->warning( kModuleName, "ReleaseMode failed (ret %d), attempt "
                                  "%d/%d",
                     (int)released, attempt + 1, kMotionReleaseAttempts );
    }
    std::this_thread::sleep_for( std::chrono::seconds( 2 ) );
  }
  _mgr->fatalError( kModuleName,
                    "Could not release the motion service after %d attempts",
                    kMotionReleaseAttempts );
}

// ------------------------------------------------------------ HW bridges

void MdlUnitreeDriver::setJointCommand( unsigned int axis,
                                        const MotorHW::cmd_t& cmd ) {
  if ( axis >= quadcontrol::unitree::kNumAxes ) return;
  _axis_cmd[axis] = cmd;  // module thread only
}

void MdlUnitreeDriver::getJointCommand( unsigned int axis,
                                        MotorHW::cmd_t& cmd ) const {
  if ( axis >= quadcontrol::unitree::kNumAxes ) return;
  cmd = _axis_cmd[axis];
}

void MdlUnitreeDriver::getJointState( unsigned int axis,
                                      MotorHW::state_t& state ) const {
  if ( axis >= quadcontrol::unitree::kNumAxes ) return;
  std::lock_guard<std::mutex> lock( _state_mutex );
  state = _axis_state[axis];
}

void MdlUnitreeDriver::setAxisEnabled( unsigned int axis, bool enabled ) {
  if ( axis >= quadcontrol::unitree::kNumAxes ) return;
  _axis_enabled[axis] = enabled;
}

bool MdlUnitreeDriver::axisEnabled( unsigned int axis ) const {
  if ( axis >= quadcontrol::unitree::kNumAxes ) return false;
  return _axis_enabled[axis];
}

MotorHW::status_t MdlUnitreeDriver::axisStatus( unsigned int axis ) const {
  if ( axis >= quadcontrol::unitree::kNumAxes ) return MotorHW::STATUS_ERROR;
  std::lock_guard<std::mutex> lock( _state_mutex );
  if ( !_state_ever_received ) return MotorHW::STATUS_STARTUP;
  if ( steadyClockUs() - _state_stamp_us > _state_timeout_us )
    return MotorHW::STATUS_ERROR;
  // mode stays 0 when the firmware rejects our frames (CRC/level) -- the
  // first thing to check when motors do not respond.
  if ( _axis_wire_mode[axis] == 0 ) return MotorHW::STATUS_ERROR;
  return MotorHW::STATUS_READY;
}

void MdlUnitreeDriver::calibrateAxis( unsigned int axis, double absAngle ) {
  if ( axis >= quadcontrol::unitree::kNumAxes ) return;
  std::lock_guard<std::mutex> lock( _state_mutex );
  const double sign = _wire.signs[axis];
  const double pos = _axis_state[axis].pos;  // controller convention
  // q_wire = sign * pos + offset; choose offset so the reading becomes
  // absAngle at the current physical pose.
  _wire.offsets[axis] += sign * ( pos - absAngle );
}

bool MdlUnitreeDriver::getIMUData( IMUHW::imudata_t& data ) {
  std::lock_guard<std::mutex> lock( _state_mutex );
  // Newer-timestamp contract (IMUHW): equal stamps are not new data either
  // -- a repeated decode must not be consumed as a fresh sample.
  if ( _imu.t < 0 || _imu.t <= data.t ) return false;  // no new data
  data = _imu;
  return true;
}

bool MdlUnitreeDriver::imuFresh() const {
  std::lock_guard<std::mutex> lock( _state_mutex );
  return _state_ever_received && _imu.t >= 0 &&
         steadyClockUs() - _state_stamp_us < _state_timeout_us;
}

bool MdlUnitreeDriver::getRemoteState( quadruped::RemoteState& out ) {
  std::lock_guard<std::mutex> lock( _state_mutex );
  if ( _remote_stamp_us == 0 ) return false;
  out = _remote;
  out.fresh =
      steadyClockUs() - _remote_stamp_us < _remote_timeout_us;
  return true;
}

// ---------------------------------------------------------------- logging

void MdlUnitreeDriver::registerLogVars_() {
  if ( _logserver ) return;  // already registered (see update()'s retry)
  auto* logserver = dynamic_cast<rtcore::LogServer*>(
      _mgr->findModule( LOGSERVER_NAME, 0 ) );
  if ( logserver == nullptr ) return;  // e.g. go2bench runs without one
  _logserver = logserver;

  namespace rc = rtcore;
  _log_ids[0] = logserver->registerVar(
      rc::LOG_DOUBLE, 1, kModuleName, "state_age_us",
      reinterpret_cast<unsigned char*>( &_log_state_age_us ) );
  _log_ids[1] = logserver->registerVar(
      rc::LOG_DOUBLE, 1, kModuleName, "lowcmd_hz",
      reinterpret_cast<unsigned char*>( &_log_lowcmd_hz ) );
  _log_ids[2] = logserver->registerVar(
      rc::LOG_INT, 1, kModuleName, "estop_flags",
      reinterpret_cast<unsigned char*>( &_log_estop_flags ) );
  _log_ids[3] = logserver->registerVar(
      rc::LOG_INT, 1, kModuleName, "remote_buttons",
      reinterpret_cast<unsigned char*>( &_log_remote_buttons ) );
  _log_ids[4] = logserver->registerVar(
      rc::LOG_FLOAT, quadcontrol::unitree::kNumAxes, kModuleName,
      "wire_tau", reinterpret_cast<unsigned char*>( _log_wire_tau ) );
  _log_ids[5] = logserver->registerVar(
      rc::LOG_FLOAT, quadcontrol::unitree::kNumAxes, kModuleName,
      "joint_pos", reinterpret_cast<unsigned char*>( _log_ctrl_q ) );
  _log_ids[6] = logserver->registerVar(
      rc::LOG_INT, 1, kModuleName, "overrun_count",
      reinterpret_cast<unsigned char*>( &_log_overrun_count ) );
  _log_ids[7] = logserver->registerVar(
      rc::LOG_DOUBLE, 1, kModuleName, "max_gap_ms",
      reinterpret_cast<unsigned char*>( &_log_max_gap_ms ) );
  // Wire-side command as put on rt/lowcmd (after sign map, clamps, friction
  // feed-forward; wire_tau above is the same stream).
  constexpr int n = quadcontrol::unitree::kNumAxes;
  _log_ids[8] = logserver->registerVar(
      rc::LOG_FLOAT, n, kModuleName, "wire_q",
      reinterpret_cast<unsigned char*>( _log_wire_q ) );
  _log_ids[9] = logserver->registerVar(
      rc::LOG_FLOAT, n, kModuleName, "wire_dq",
      reinterpret_cast<unsigned char*>( _log_wire_dq ) );
  _log_ids[10] = logserver->registerVar(
      rc::LOG_FLOAT, n, kModuleName, "wire_kp",
      reinterpret_cast<unsigned char*>( _log_wire_kp ) );
  _log_ids[11] = logserver->registerVar(
      rc::LOG_FLOAT, n, kModuleName, "wire_kd",
      reinterpret_cast<unsigned char*>( _log_wire_kd ) );
  _log_ids[12] = logserver->registerVar(
      rc::LOG_INT, 1, kModuleName, "wire_clamp",
      reinterpret_cast<unsigned char*>( &_log_wire_clamp ) );
  _log_ids[13] = logserver->registerVar(
      rc::LOG_INT, 1, kModuleName, "wire_damping",
      reinterpret_cast<unsigned char*>( &_log_wire_damping ) );
}

void MdlUnitreeDriver::unregisterLogVars_() {
  // Shared teardown: revalidates the LogServer pointer (go2robot destroys
  // it before cleanupHardware() deactivates us), deletes the ids, zeroes
  // everything. Unregistering from deactivate() (not uninit) is deliberate
  // -- by uninit() the LogServer is long gone and the guard makes this a
  // no-op.
  quadruped::unregisterLogVars( _mgr, _logserver, _log_ids.data(),
                                _log_ids.size() );
}
