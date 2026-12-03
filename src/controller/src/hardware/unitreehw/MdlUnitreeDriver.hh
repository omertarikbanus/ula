/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef MDLUNITREEDRIVER_HH
#define MDLUNITREEDRIVER_HH

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <thread>

#include "UnitreeJointMap.hh"

#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "core/EstopLatch.hh"
#include "core/PlantHealth.hh"
#include "core/RemoteState.hh"
#include "hardware/IMUHW.hh"
#include "hardware/MotorHW.hh"
#include "rtcore/Module.hh"

namespace rtcore {
class LogServer;
}

/** \brief DDS master module for the Unitree Go2 low-level interface.
 *
 * Occupies the actuator-module slot (order ACTUATOR_MODULES, period 1), the
 * same slot MdlSimDriver occupies in the simulation: once per control cycle,
 * after every controller has written its MotorHW commands, this module
 * encodes them into a CRC'd LowCmd and publishes rt/lowcmd at 500 Hz. The
 * rt/lowstate stream is received on the CycloneDDS callback thread, copied
 * and decoded into a mutex-guarded snapshot (joint states, IMU, wireless
 * remote) that the hardware wrappers serve to the module stack.
 *
 * Watchdogs (see docs/GO2_HARDWARE_MODE_PLAN.md §6.1) run inside update(),
 * below the module stack's authority: stale state, non-finite commands,
 * remote L2+B and sustained loop overruns force a damping command. Because a
 * frozen update() cannot run its own watchdog, a separate monitor thread
 * watches the inter-update gap and force-publishes damping frames while the
 * module loop is stalled.
 */
class MdlUnitreeDriver : public rtcore::Module,
                         public quadruped::EstopLatch,
                         public quadruped::RemoteStateProvider,
                         public quadruped::PlantHealthProvider {
 public:
  MdlUnitreeDriver();
  ~MdlUnitreeDriver() override;

  // rtcore::Module
  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  // quadruped::RemoteStateProvider
  bool getRemoteState( quadruped::RemoteState& out ) override;

  // ---- Bridges used by Go2MotorHW / Go2IMUHW (module thread) ----
  void setJointCommand( unsigned int axis, const MotorHW::cmd_t& cmd );
  void getJointCommand( unsigned int axis, MotorHW::cmd_t& cmd ) const;
  void getJointState( unsigned int axis, MotorHW::state_t& state ) const;
  void setAxisEnabled( unsigned int axis, bool enabled );
  bool axisEnabled( unsigned int axis ) const;
  MotorHW::status_t axisStatus( unsigned int axis ) const;
  // Bring-up/calibration aid: re-zeroes the wire offset so the reading
  // becomes absAngle at the current pose. Must not run concurrently with
  // the control loop -- _wire is read un-locked on the 500 Hz path (the
  // function is currently uncalled in-tree).
  void calibrateAxis( unsigned int axis, double absAngle );
  bool getIMUData( IMUHW::imudata_t& data );
  bool imuFresh() const;

  // ---- Watchdog / operator interface ----
  // Bit values live in core/EstopLatch.hh (they are the estop_flags log
  // contract) and are aliased here so driver code reads kEstop*.
  enum EstopBits : uint32_t {
    kEstopNone = 0,
    // B5: a fresh->stale state transition latches this bit and it STAYS set
    // until clearLatchedEstop(). A comms blip must not silently resume full
    // commands. Exception: the bring-up window before the first state ever
    // arrives keeps auto-clearing -- that is the normal startup state, not
    // the loss of a working stream. Note the interaction with the SDK
    // lost-wakeup recovery: the monitor can restore the stream, but control
    // stays damped until an explicit re-arm -- restoring data is not
    // permission to move.
    kEstopStateStale = quadruped::estop::kStateStale,
    kEstopRemote = quadruped::estop::kRemote,  // remote L2+B / deadman
    // Latched: sustained loop overruns (update() streak watchdog) or a loop
    // stall detected by the monitor thread. The latch is only cleared by
    // clearLatchedEstop() (i.e. process restart; a supervisor arbiter may
    // call it later). While set, assembleAndPublish_() emits damping wire
    // commands, so once the loop resumes it keeps damping.
    kEstopOverrun = quadruped::estop::kOverrun,
    kEstopFall = quadruped::estop::kFall,  // MdlGo2Safety fall detection
  };

  uint32_t estopFlags() const override { return _estop_flags.load(); }
  /** \brief Latch estop bits (fall/deadman: MdlGo2Safety). While any bit is
   * set, assembleAndPublish_() emits damping wire commands. */
  void latchEstop( uint32_t flags ) override;
  /** \brief Operator re-arm: clears every latched estop bit and re-arms the
   * staleness latch (B5); a persisting condition re-latches. No in-tree
   * caller today -- a process restart is currently the only way back. */
  void clearLatchedEstop();
  bool stateFresh() const override;
  int64_t stateAgeUs() const;

  /** \brief Master servo switch. When false, frames are published with
   * mode 0x00 (motors off) -- used by the passive-listen bench mode (H1)
   * where any torque output would resist hand-moving the joints.
   */
  void setServoEnabled( bool enabled ) { _servo_enabled = enabled; }
  bool servoEnabled() const { return _servo_enabled; }

  /** \brief Publishes `count` damping frames spaced by one control period.
   * Used on shutdown paths so the keep-alive stream never ends on a stale
   * command (the Go2 firmware keeps executing whatever it last received).
   */
  void publishDampingFrames( int count );

  /** \brief Monotonic microseconds on the driver's shared steady clock. */
  static int64_t steadyClockUs();

 private:
  bool readConfig_();
  void lowStateHandler_( const void* message );  // DDS callback thread
  void decodeSnapshotLocked_();                  // caller holds _state_mutex
  void assembleAndPublish_();
  void waitForFreshState_();
  void checkBattery_();
  void releaseMotionService_();
  // Frame plumbing shared by the module and monitor paths: the 20-slot
  // skeleton (head/flags + stop-valued slots), the 12-slot damping write,
  // and the monitor's mode-refresh + CRC + publish. Keeping each in one
  // place is what keeps _lowcmd and _damp_frame from drifting apart.
  void initLowCmdFrame_( unitree_go::msg::dds_::LowCmd_& frame );
  void writeDampSlots_( unitree_go::msg::dds_::LowCmd_& frame,
                        const quadcontrol::unitree::AxisWireCommand& damp );
  void publishDampFrame_();  // monitor thread: _damp_frame under _publish_mutex
  std::shared_ptr<
      unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_>>
  makeSubscriber_();
  void buildDampFrame_();
  void monitorLoop_();
  void stopMonitor_();
  void resubscribeLowState_();
  void publishFrame_();
  void registerLogVars_();
  void unregisterLogVars_();

  // ---- configuration (read once in init) ----
  int _domain_id = 0;
  std::string _network_interface = "lo";
  std::string _lowcmd_topic = "rt/lowcmd";
  std::string _lowstate_topic = "rt/lowstate";
  uint8_t _motor_cmd_mode = 0x01;  // Go2 servo (PMSM) mode
  bool _release_motion_service = false;
  int64_t _state_timeout_us = 20000;
  int64_t _stall_timeout_us = 20000;  // loop-stall watchdog (10 periods)
  int64_t _remote_timeout_us = 3000000;
  double _kd_damp = 2.0;
  int _min_soc = 20;  // percent; 0 disables the check (simulator reports 0)
  // Joint-friction feedforward (B8): the Go2 actuators carry significant
  // Coulomb + viscous friction (Unitree's own go2 model: frictionloss 0.2
  // Nm, damping 0.1 Nm s/rad). Uncompensated, the MIT-mode trot sags into a
  // crouch and swing tracking lags. 0 disables the respective term.
  double _joint_friction_tau = 0.2;      // Nm, Coulomb
  double _joint_friction_damping = 0.1;  // Nm s/rad, viscous
  quadcontrol::unitree::WireConfig _wire;

  // ---- DDS ----
  std::shared_ptr<unitree::robot::ChannelPublisher<
      unitree_go::msg::dds_::LowCmd_>>
      _publisher;
  std::shared_ptr<unitree::robot::ChannelSubscriber<
      unitree_go::msg::dds_::LowState_>>
      _subscriber;
  // unitree_sdk2's channel dispatch thread ("rlsnr") can lose a wakeup and
  // sleep forever while the DDS reader keeps receiving (observed in
  // loopback: the joint/IMU decode froze mid-run; gdb showed the thread
  // parked in Cond::Wait with live receive threads). The SDK ships as a
  // prebuilt archive so the race cannot be patched; the stall monitor
  // detects the silent stream and re-subscribes -- a fresh channel gets a
  // fresh dispatch thread. The wedged channel is kept here forever:
  // destroying a channel whose dispatch thread is parked risks the
  // CycloneDDS-CXX 0.10.2 destruction race (same reason uninit() leaks).
  std::vector<std::shared_ptr<unitree::robot::ChannelSubscriber<
      unitree_go::msg::dds_::LowState_>>>
      _dead_subscribers;
  std::atomic<uint32_t> _resubscribe_count{0};
  uint32_t _seen_resubscribe_count = 0;  // main thread only
  int64_t _last_resubscribe_us = 0;      // monitor thread only
  // Zero-initialized once and reused: the CRC covers padding bytes, so the
  // whole struct must stay deterministic (unitree_sdk2 PR #31 failure mode).
  unitree_go::msg::dds_::LowCmd_ _lowcmd{};
  // Monitor-thread copy of the damping frame, never mixed with _lowcmd.
  // Publish serialization between the module thread (_lowcmd) and the
  // monitor thread (_damp_frame): CycloneDDS Write() is itself thread-safe
  // per DataWriter and the two frame structs are never shared, so this is
  // deliberately belt-and-suspenders -- it makes the two-writer contract
  // explicit and cheap (uncontended) instead of relying on that DDS
  // guarantee, and keeps a future shared frame struct correct for free.
  unitree_go::msg::dds_::LowCmd_ _damp_frame{};
  std::mutex _publish_mutex;

  // ---- state snapshot (DDS thread writes, module thread reads) ----
  mutable std::mutex _state_mutex;
  unitree_go::msg::dds_::LowState_ _lowstate{};
  int64_t _state_stamp_us = 0;
  // Written by the DDS thread, read by the module and monitor threads.
  std::atomic<bool> _state_ever_received{false};
  std::array<MotorHW::state_t, quadcontrol::unitree::kNumAxes> _axis_state{};
  std::array<uint8_t, quadcontrol::unitree::kNumAxes> _axis_wire_mode{};
  IMUHW::imudata_t _imu{};
  quadruped::RemoteState _remote{};
  int64_t _remote_stamp_us = 0;

  // ---- commands (module thread only) ----
  std::array<MotorHW::cmd_t, quadcontrol::unitree::kNumAxes> _axis_cmd{};
  std::array<bool, quadcontrol::unitree::kNumAxes> _axis_enabled{};

  // ---- watchdogs and health ----
  std::atomic<uint32_t> _estop_flags{0};
  // Distinguishes the bring-up auto-clear window from a latched staleness
  // (see kEstopStateStale); atomic because clearLatchedEstop() may run on
  // another thread once an operator re-arm exists.
  std::atomic<bool> _state_stale_latched{false};
  std::atomic<bool> _servo_enabled{true};
  std::atomic<int64_t> _last_update_us{0};  // module thread stores,
                                            // monitor thread loads
  std::atomic<int> _overrun_streak{0};
  uint64_t _publish_count = 0;
  int64_t _publish_window_start_us = 0;
  // ---- stall monitor thread ----
  std::thread _monitor_thread;
  std::atomic<bool> _monitor_run{false};
  // Armed by the first update() of an activation (NOT by activate(): the
  // module manager's remaining bring-up, e.g. the RL policy load, may block
  // for tens of ms between the two) and disarmed in deactivate().
  std::atomic<bool> _monitor_armed{false};
  std::atomic<uint32_t> _stall_events{0};  // one increment per stall episode
  uint32_t _seen_stall_events = 0;         // module thread only

  // ---- LogServer variables ----
  rtcore::LogServer* _logserver = nullptr;  // found in activate(), may be null
  std::array<uintptr_t, 14> _log_ids{};
  double _log_state_age_us = 0.0;
  double _log_lowcmd_hz = 0.0;
  int _log_estop_flags = 0;
  int _log_remote_buttons = 0;
  // Last wire-side torque written by assembleAndPublish_. While the monitor
  // force-damps a frozen loop this buffer keeps the last controller values
  // (update() is not running to refresh it) -- that is the diagnostic point:
  // it shows what the loop commanded when it stalled.
  float _log_wire_tau[quadcontrol::unitree::kNumAxes] = {};
  float _log_ctrl_q[quadcontrol::unitree::kNumAxes] = {};
  // Full wire command of the last frame (module thread only).
  float _log_wire_q[quadcontrol::unitree::kNumAxes] = {};
  float _log_wire_dq[quadcontrol::unitree::kNumAxes] = {};
  float _log_wire_kp[quadcontrol::unitree::kNumAxes] = {};
  float _log_wire_kd[quadcontrol::unitree::kNumAxes] = {};
  int _log_wire_clamp = 0;    // OR of AxisWireCommand::clamped over the axes
  int _log_wire_damping = 0;  // 1 if estop or any axis fell back to damping
  int _log_overrun_count = 0;
  double _log_max_gap_ms = 0.0;
};

#endif  // MDLUNITREEDRIVER_HH
