/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

/** \file go2probe.cc
 *
 * Independent DDS observer for the Go2 testing pipeline
 * (docs/GO2_TESTING_PIPELINE.md). Deliberately shares no code with the
 * controller: it validates the DDS plant itself, not our driver.
 *
 * Modes:
 *   lowstate [s] [domain] [iface]  -- subscribe rt/lowstate; report rate,
 *                                     tick monotonicity, quaternion, joints
 *   lowcmd  [s] [domain] [iface]   -- subscribe rt/lowcmd; verify the CRC of
 *                                     every frame and count damping frames
 *                                     (kp=0 sentinel-encoded), used by the
 *                                     fault-injection stage
 *
 * Defaults: 5 s, domain 1, interface "lo" (the unitree_mujoco loopback).
 * The final "PROBE RESULT ..." line is machine-readable for the harness.
 */

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>

#include <unitree/dds_wrapper/common/crc.h>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

using unitree_go::msg::dds_::LowCmd_;
using unitree_go::msg::dds_::LowState_;
using unitree_go::msg::dds_::SportModeState_;

namespace {

constexpr double kPosStopF = 2.146e9;

std::atomic<bool> g_done{false};

void on_signal( int ) { g_done = true; }

int64_t steadyUs() {
  static const std::chrono::time_point<std::chrono::steady_clock> epoch =
      std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - epoch )
      .count();
}

struct LowStateStats {
  std::mutex mutex;
  LowState_ msg{};
  int64_t stamp_us = 0;
  uint64_t count = 0;
  bool tick_monotonic = true;
  uint32_t last_tick = 0;
  double quat_norm_min = 1.0;
  double quat_norm_max = 1.0;
  bool joints_finite = true;
  // Base position from rt/sportmodestate. The loopback simulator publishes
  // the IMU-site world position there (ground truth, used only as evidence
  // that the robot travels); on the real robot the topic disappears once
  // the motion service is released.
  uint64_t pos_count = 0;
  float pos0[3] = {0, 0, 0};
  float pos[3] = {0, 0, 0};
  float z_min = 1e9f;
};

struct LowCmdStats {
  std::mutex mutex;
  uint64_t count = 0;
  uint64_t crc_ok = 0;
  uint64_t crc_bad = 0;
  uint64_t damping_frames = 0;
  uint64_t servo_off_frames = 0;
};

int runLowStateProbe( double seconds, int domain, const std::string& iface ) {
  LowStateStats st;
  unitree::robot::ChannelSubscriberPtr<LowState_> sub;
  {
    sub = std::make_shared<unitree::robot::ChannelSubscriber<LowState_>>(
        "rt/lowstate" );
    sub->InitChannel(
        [ &st ]( const void* m ) {
          std::lock_guard<std::mutex> lock( st.mutex );
          const auto& msg = *(const LowState_*)m;
          // The loopback bridge publishes faster than physics steps, so
          // equal consecutive ticks are normal; only decreases are faults.
          if ( st.count > 0 && msg.tick() < st.last_tick )
            st.tick_monotonic = false;
          st.last_tick = msg.tick();
          const auto& q = msg.imu_state().quaternion();
          const double norm = std::sqrt( (double)q[0] * q[0] +
                                         (double)q[1] * q[1] +
                                         (double)q[2] * q[2] +
                                         (double)q[3] * q[3] );
          if ( st.count == 0 ) {
            st.quat_norm_min = norm;
            st.quat_norm_max = norm;
          } else {
            if ( norm < st.quat_norm_min ) st.quat_norm_min = norm;
            if ( norm > st.quat_norm_max ) st.quat_norm_max = norm;
          }
          for ( int i = 0; i < 12; ++i ) {
            if ( !std::isfinite( msg.motor_state()[i].q() ) ||
                 !std::isfinite( msg.motor_state()[i].dq() ) )
              st.joints_finite = false;
          }
          st.msg = msg;
          st.stamp_us = steadyUs();
          ++st.count;
        },
        1 );
  }
  unitree::robot::ChannelSubscriberPtr<SportModeState_> sport_sub =
      std::make_shared<unitree::robot::ChannelSubscriber<SportModeState_>>(
          "rt/sportmodestate" );
  sport_sub->InitChannel(
      [ &st ]( const void* m ) {
        std::lock_guard<std::mutex> lock( st.mutex );
        const auto& p = ( (const SportModeState_*)m )->position();
        if ( st.pos_count == 0 )
          for ( int i = 0; i < 3; ++i ) st.pos0[i] = p[i];
        for ( int i = 0; i < 3; ++i ) st.pos[i] = p[i];
        if ( p[2] < st.z_min ) st.z_min = p[2];
        ++st.pos_count;
      },
      1 );

  const int64_t start = steadyUs();
  uint64_t last_count = 0;
  while ( !g_done &&
          steadyUs() - start < (int64_t)( seconds * 1e6 ) ) {
    sleep( 1 );
    std::lock_guard<std::mutex> lock( st.mutex );
    printf( "[probe lowstate] rate=%6.1f Hz tick=%u q=[%.3f %.3f %.3f %.3f] "
            "FR_knee_q=%7.3f pos=[%.3f %.3f %.3f]\n",
            (double)( st.count - last_count ),
            st.count ? st.msg.tick() : 0u, st.msg.imu_state().quaternion()[0],
            st.msg.imu_state().quaternion()[1],
            st.msg.imu_state().quaternion()[2],
            st.msg.imu_state().quaternion()[3],
            st.count ? st.msg.motor_state()[2].q() : 0.0f, st.pos[0],
            st.pos[1], st.pos[2] );
    last_count = st.count;
  }

  std::lock_guard<std::mutex> lock( st.mutex );
  const double rate = (double)st.count / seconds;
  const bool rate_ok = rate > 400.0;  // C++ bridge publishes ~1 kHz
  const bool quat_ok = st.count > 0 && std::fabs( st.quat_norm_min - 1.0 ) < 0.01 &&
                       std::fabs( st.quat_norm_max - 1.0 ) < 0.01;
  const bool pass = st.count > 0 && rate_ok && st.tick_monotonic && quat_ok &&
                    st.joints_finite;
  printf( "PROBE RESULT mode=lowstate pass=%d frames=%llu rate_hz=%.1f "
          "tick_non_decreasing=%d quat_norm=[%.4f,%.4f] joints_finite=%d\n",
          pass ? 1 : 0, (unsigned long long)st.count, rate,
          st.tick_monotonic ? 1 : 0, st.quat_norm_min, st.quat_norm_max,
          st.joints_finite ? 1 : 0 );
  if ( st.pos_count > 0 )
    printf( "PROBE BASE dx=%.3f dy=%.3f travel_xy=%.3f z_end=%.3f "
            "z_min=%.3f\n",
            st.pos[0] - st.pos0[0], st.pos[1] - st.pos0[1],
            std::hypot( st.pos[0] - st.pos0[0], st.pos[1] - st.pos0[1] ),
            st.pos[2], st.z_min );
  return pass ? 0 : 1;
}

int runLowCmdProbe( double seconds, int domain, const std::string& iface ) {
  LowCmdStats st;
  unitree::robot::ChannelSubscriberPtr<LowCmd_> sub;
  {
    sub = std::make_shared<unitree::robot::ChannelSubscriber<LowCmd_>>(
        "rt/lowcmd" );
    sub->InitChannel(
        [ &st ]( const void* m ) {
          std::lock_guard<std::mutex> lock( st.mutex );
          const LowCmd_& msg = *(const LowCmd_*)m;
          // The simulator ignores the CRC; this probe is the correctness
          // check for our publisher (padding-deterministic, 808 of 812 B).
          const uint32_t crc = crc32_core( (uint32_t*)&msg,
                                           ( sizeof( LowCmd_ ) >> 2 ) - 1 );
          if ( crc == msg.crc() )
            ++st.crc_ok;
          else
            ++st.crc_bad;
          bool damping = true;
          for ( int i = 0; i < 12; ++i ) {
            const auto& mc = msg.motor_cmd()[i];
            if ( mc.kp() != 0.0f || (double)mc.q() != kPosStopF )
              damping = false;
          }
          if ( damping ) ++st.damping_frames;
          if ( msg.motor_cmd()[0].mode() == 0x00 ) ++st.servo_off_frames;
          ++st.count;
        },
        1 );
  }

  const int64_t start = steadyUs();
  while ( !g_done && steadyUs() - start < (int64_t)( seconds * 1e6 ) ) sleep( 1 );

  std::lock_guard<std::mutex> lock( st.mutex );
  const double rate = (double)st.count / seconds;
  printf( "PROBE RESULT mode=lowcmd frames=%llu rate_hz=%.1f crc_ok=%llu "
          "crc_bad=%llu damping=%llu servo_off=%llu\n",
          (unsigned long long)st.count, rate,
          (unsigned long long)st.crc_ok, (unsigned long long)st.crc_bad,
          (unsigned long long)st.damping_frames,
          (unsigned long long)st.servo_off_frames );
  // CRC correctness of our stream is the pass criterion; frame presence
  // depends on whether a controller is running.
  const bool pass = st.crc_bad == 0;
  return pass ? 0 : 1;
}

}  // namespace

int main( int argc, char** argv ) {
  if ( argc < 2 ) {
    printf( "Usage: %s <lowstate|lowcmd> [seconds=5] [domain=1] "
            "[interface=lo]\n",
            argv[0] );
    return 1;
  }
  const std::string mode = argv[1];
  const double seconds = argc > 2 ? atof( argv[2] ) : 5.0;
  const int domain = argc > 3 ? atoi( argv[3] ) : 1;
  const std::string iface = argc > 4 ? argv[4] : "lo";

  signal( SIGINT, on_signal );
  signal( SIGTERM, on_signal );

  unitree::robot::ChannelFactory::Instance()->Init( domain, iface );
  printf( "[probe] mode=%s seconds=%.1f domain=%d iface=%s\n", mode.c_str(),
          seconds, domain, iface.c_str() );

  int rc;
  if ( mode == "lowstate" )
    rc = runLowStateProbe( seconds, domain, iface );
  else if ( mode == "lowcmd" )
    rc = runLowCmdProbe( seconds, domain, iface );
  else {
    printf( "Unknown mode '%s'\n", mode.c_str() );
    return 1;
  }
  // ChannelFactory::Release() is deliberately not called: destroying a
  // participant with a live listener channel races in CycloneDDS-CXX 0.10.2
  // (EntityDelegate::prevent_callbacks assert). Process exit reclaims it.
  return rc;
}
