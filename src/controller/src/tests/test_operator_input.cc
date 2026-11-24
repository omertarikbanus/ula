/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

/** \file test_operator_input.cc
 *
 * Integration tests for the operator path that do not need DDS, hardware or
 * a simulator:
 *
 *  - the shared-memory snapshot reader/writer contract (seqlock, malformed
 *    records, name validation);
 *  - OperatorSnapshotInput's cached-tick and freshness rules, which are what
 *    stop a control-rate poll from extending operator input validity;
 *  - the legal-transition gate between the arbiter and the Supervisor;
 *  - the sensed stand-up/balance monitor.
 *
 * The test creates and owns its own POSIX shm object; nothing here touches a
 * running controller, a device or a network interface.
 */

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <string>

#include "core/RemoteState.hh"
#include "supervisor/OperatorModeRequest.hh"
#include "supervisor/OperatorPlantMonitor.hh"
#include "supervisor/OperatorSnapshot.hh"
#include "supervisor/OperatorSnapshotInput.hh"

using namespace quadruped;

namespace {

int g_failures = 0;

#define CHECK( cond )                                              \
  do {                                                             \
    if ( !( cond ) ) {                                             \
      ++g_failures;                                                \
      std::printf( "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond ); \
    }                                                              \
  } while ( 0 )

// A test-owned POSIX shm object with a movable writer window.  The writer
// mirrors what the Python feeder does: an odd seqlock while writing, an even
// one when the record is complete.
//
// The caller fills a private shadow record through wire(); publish() copies
// that shadow into the shared object strictly inside the odd window.  Writing
// the body while the sequence word is still even -- which is what this helper
// used to do -- makes the seqlock meaningless: a concurrent reader would see
// a half-updated body with a "complete" mark and accept a mixed record.  The
// concurrent torn-read test relies on this being a real seqlock.
class SharedRecord {
 public:
  explicit SharedRecord( std::string name ) : name_( std::move( name ) ) {
    ::shm_unlink( ( "/" + name_ ).c_str() );
    fd_ = ::shm_open( ( "/" + name_ ).c_str(), O_CREAT | O_RDWR | O_EXCL, 0600 );
  }

  ~SharedRecord() {
    close();
    ::shm_unlink( ( "/" + name_ ).c_str() );
  }

  bool ok() const { return fd_ >= 0; }

  void close() {
    if ( fd_ >= 0 ) {
      ::close( fd_ );
      fd_ = -1;
    }
  }

  bool prepare() {
    if ( ::ftruncate( fd_, sizeof( OperatorSnapshotWire ) ) != 0 ) return false;
    void* map = ::mmap( nullptr, sizeof( OperatorSnapshotWire ), PROT_READ | PROT_WRITE,
                        MAP_SHARED, fd_, 0 );
    if ( map == MAP_FAILED ) return false;
    shared_ = static_cast< OperatorSnapshotWire* >( map );
    shadow_ = OperatorSnapshotWire{};
    return true;
  }

  /** Fields to fill; not visible to a reader until publish(). */
  OperatorSnapshotWire* wire() { return &shadow_; }

  /** Copy the shadow record into shared memory inside the odd window. */
  void publish() {
    const std::uint64_t odd = ++seq_ | 1u;
    __atomic_store_n( &shared_->seq, odd, __ATOMIC_RELEASE );
    std::memcpy( static_cast< void* >( reinterpret_cast< char* >( shared_ ) +
                                       sizeof( std::uint64_t ) ),
                 reinterpret_cast< const char* >( &shadow_ ) +
                     sizeof( std::uint64_t ),
                 sizeof( OperatorSnapshotWire ) - sizeof( std::uint64_t ) );
    __atomic_store_n( &shared_->seq, odd + 1u, __ATOMIC_RELEASE );
    seq_ = odd + 1u;
  }

  /** Shared object, for a reader or for tests that write it directly. */
  OperatorSnapshotWire* shared() { return shared_; }

  std::uint64_t nextSequence() const { return seq_ + 2u; }

 private:
  std::string name_;
  int fd_ = -1;
  OperatorSnapshotWire* shared_ = nullptr;
  OperatorSnapshotWire shadow_{};
  std::uint64_t seq_ = 0;
};

void fillFrame( OperatorSnapshotWire* w, std::uint64_t session,
                std::uint64_t sequence ) {
  w->magic = kOperatorSnapshotMagic;
  w->version = kOperatorSnapshotVersion;
  w->flags = kSnapshotPresent | kSnapshotReaderAlive | kSnapshotStateFresh;
  w->session = session;
  w->sequence = sequence;
  w->t = 1.0;
  w->lx = 0.0f;
  w->ly = 0.5f;
  w->rx = 0.0f;
  w->ry = 0.0f;
  w->l2 = 0.0f;
  w->r2 = 0.0f;
  w->buttons = static_cast< std::uint16_t >( kRemoteBtnR1 | kRemoteBtnA );
}

// ---------------------------------------------------------------------------

void testSnapshotNameValidation() {
  CHECK( isValidOperatorSnapshotName( "ula_operator_1" ) );
  CHECK( isValidOperatorSnapshotName( "a.b-c_9" ) );
  CHECK( !isValidOperatorSnapshotName( "" ) );
  CHECK( !isValidOperatorSnapshotName( "/absolute" ) );
  CHECK( !isValidOperatorSnapshotName( "with/slash" ) );
  CHECK( isValidOperatorSnapshotName( ".." ) );  // the alphabet allows dots
  CHECK( !isValidOperatorSnapshotName( "space name" ) );
}

void testMissingObjectFailsClosed() {
  std::string error;
  OperatorSnapshotReader reader;
  CHECK( !reader.attach( "ula_test_missing_object", &error ) );
  CHECK( !error.empty() );
  CHECK( !reader.attached() );
}

// A tick with no readable record, a malformed record and an invalid
// (disconnected) record must all yield unusable levels, never a fabricated
// press and never a fresh sample.
void testMalformedAndInvalidRecordsFailClosed() {
  SharedRecord rec( "ula_test_operator_bad" );
  CHECK( rec.ok() );
  CHECK( rec.prepare() );

  OperatorSnapshotInput input;
  std::string error;
  CHECK( input.attach( "ula_test_operator_bad", &error ) );

  // Nothing published yet: flags/magic are zero -> readable false.
  OperatorSample s = input.poll( 1.0 );
  CHECK( !s.levels_valid );
  CHECK( !s.frame.fresh );
  CHECK( !s.frame.new_frame );
  CHECK( !s.frame.arm );

  // Malformed magic.
  fillFrame( rec.wire(), 7, 1 );
  rec.wire()->magic = 0u;
  rec.publish();
  s = input.poll( 1.1 );
  CHECK( !s.levels_valid );

  // Valid record but the source says disconnected/stale.
  fillFrame( rec.wire(), 7, 2 );
  rec.wire()->flags = 0u;
  rec.publish();
  s = input.poll( 1.2 );
  CHECK( !s.levels_valid );
  CHECK( !s.frame.fresh );
  CHECK( !s.frame.arm );
  CHECK( input.receivedFrames() > 0 );
}

// The core anti-replay property: one received record produces exactly one
// new frame; later control ticks reuse it without creating an edge, and the
// cached levels stop being usable once the local timeout passes.
void testCachedTicksDoNotExtendValidity() {
  OperatorSnapshotInputConfig cfg;
  cfg.input_timeout_s = 0.10;
  OperatorSnapshotInput input( cfg );

  SharedRecord rec( "ula_test_operator_cached" );
  CHECK( rec.ok() );
  CHECK( rec.prepare() );
  std::string error;
  CHECK( input.attach( "ula_test_operator_cached", &error ) );

  fillFrame( rec.wire(), 3, 41 );
  rec.publish();

  OperatorSample first = input.poll( 2.000 );
  CHECK( first.frame.new_frame );
  CHECK( first.levels_valid );
  CHECK( first.frame.fresh );
  CHECK( first.frame.deadman );
  CHECK( first.frame.arm );
  CHECK( !first.frame.stop );
  CHECK( !first.frame.passive );
  CHECK( !first.frame.sticks_neutral );  // ly = 0.5
  CHECK( std::fabs( first.ly - 0.5f ) < 1e-6f );

  // Same record polled again: cached, no new frame, still within timeout.
  OperatorSample cached = input.poll( 2.050 );
  CHECK( !cached.frame.new_frame );
  CHECK( cached.frame.fresh );
  CHECK( cached.levels_valid );

  // Past the local timeout the cached sample must go neutral and unusable.
  OperatorSample expired = input.poll( 2.500 );
  CHECK( !expired.frame.new_frame );
  CHECK( !expired.frame.fresh );
  CHECK( !expired.levels_valid );
  CHECK( !expired.frame.deadman );
  CHECK( !expired.frame.arm );
  CHECK( expired.lx == 0.0f && expired.ly == 0.0f );

  CHECK( input.receivedFrames() == 1u );
}

// A new session (decoder restart) must be delivered as a new frame so the
// arbiter can latch a reconnect instead of treating it as a continuation.
void testNewSessionIsANewFrame() {
  OperatorSnapshotInput input;
  SharedRecord rec( "ula_test_operator_session" );
  CHECK( rec.ok() );
  CHECK( rec.prepare() );
  std::string error;
  CHECK( input.attach( "ula_test_operator_session", &error ) );

  fillFrame( rec.wire(), 10, 1 );
  rec.publish();
  OperatorSample a = input.poll( 3.0 );
  CHECK( a.frame.new_frame );
  CHECK( a.frame.session == 10u );

  fillFrame( rec.wire(), 11, 1 );  // restart: same sequence, new session
  rec.publish();
  OperatorSample b = input.poll( 3.01 );
  CHECK( b.frame.new_frame );
  CHECK( b.frame.session == 11u );
  CHECK( input.receivedFrames() == 2u );
}

// Defined below; declared here for the snapshot->arbiter chain test.
OperatorPlantInput healthyPlant();

// A snapshot record driven through the adapter and the real arbiter: the
// chain must advance exactly one legal step per deliberate edge, and stop
// with the damping latch.  This is the integration the Supervisor relies on;
// it needs no DDS or hardware.
void testSnapshotDrivesArbiterOneLegalStepAtATime() {
  SharedRecord rec( "ula_test_operator_chain" );
  CHECK( rec.ok() );
  CHECK( rec.prepare() );

  OperatorSnapshotInput input;
  std::string error;
  CHECK( input.attach( "ula_test_operator_chain", &error ) );

  OperatorModeArbiter arbiter;
  OperatorPlantMonitor monitor;
  OperatorPlantInput plant = healthyPlant();

  double now = 0.0;
  std::uint64_t seq = 0;

  auto publish = [&]( std::uint16_t buttons ) {
    fillFrame( rec.wire(), 1, ++seq );
    rec.wire()->buttons = buttons;
    rec.wire()->ly = 0.0f;
    rec.publish();
  };
  auto tick = [&]( double dt ) {
    now += dt;
    OperatorSample s = input.poll( now );
    const OperatorMode current = arbiter.mode();
    PlantObservation o = monitor.update(
        now, plant, current == OperatorMode::StandUp,
        current == OperatorMode::BalanceStand );
    return arbiter.update( now, s.frame, o );
  };
  auto run = [&]( double seconds, std::uint16_t buttons ) {
    const double end = now + seconds;
    double next_pub = now;
    while ( now + 1e-12 < end ) {
      if ( now + 1e-12 >= next_pub ) {
        publish( buttons );
        next_pub += 0.02;
      }
      tick( 0.002 );
    }
  };

  // Startup: neutral + deadman, no edge.
  run( 0.40, kRemoteBtnR1 );
  CHECK( arbiter.latched() );
  CHECK( arbiter.mode() == OperatorMode::Passive );

  // Edge 1 clears the startup latch but stays PASSIVE/damped.
  publish( kRemoteBtnR1 | kRemoteBtnA );
  OperatorCommand c = tick( 0.002 );
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( !c.latched );
  CHECK( c.armed );
  CHECK( operatorStepAllowed( OperatorMode::Passive, c.mode, false ) );

  // Edge 2 requests STAND_UP (one step).
  run( 0.30, kRemoteBtnR1 );
  publish( kRemoteBtnR1 | kRemoteBtnA );
  c = tick( 0.002 );
  CHECK( c.mode == OperatorMode::StandUp );
  CHECK( operatorStepAllowed( OperatorMode::Passive, c.mode, false ) );

  // Sensed stand-up pose for the dwell; edge 3 requests BALANCE_STAND.
  run( 0.40, kRemoteBtnR1 );
  publish( kRemoteBtnR1 | kRemoteBtnA );
  c = tick( 0.002 );
  CHECK( c.mode == OperatorMode::BalanceStand );
  CHECK( operatorStepAllowed( OperatorMode::StandUp, c.mode, false ) );

  // Settled balance dwell; edge 4 requests LOCOMOTION (MPC+WBIC).
  run( 0.35, kRemoteBtnR1 );
  publish( kRemoteBtnR1 | kRemoteBtnA );
  c = tick( 0.002 );
  CHECK( c.mode == OperatorMode::Locomotion );
  CHECK( operatorStepAllowed( OperatorMode::BalanceStand, c.mode, false ) );

  // Stop chord wins over everything and latches damping.
  publish( kRemoteBtnR1 | kRemoteBtnL2 | kRemoteBtnB );
  c = tick( 0.002 );
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.damping );
  CHECK( c.latch == OperatorLatch::Stop );
}

// ---------------------------------------------------------------------------

// A dead or torn link must not hand out the previous stick/button values,
// even behind a false validity flag: a future consumer that forgets the flag
// would drive with them, and the buttons are logged unconditionally.
void testUnreadableTickCarriesNoStaleLevels() {
  SharedRecord rec( "ula_test_operator_stale_levels" );
  CHECK( rec.ok() );
  CHECK( rec.prepare() );

  OperatorSnapshotInput input;
  std::string error;
  CHECK( input.attach( "ula_test_operator_stale_levels", &error ) );

  OperatorSnapshotWire* w = rec.wire();
  fillFrame( w, 1, 1 );
  w->lx = 0.8f;
  w->buttons = static_cast< std::uint16_t >( kRemoteBtnR1 | kRemoteBtnA );
  rec.publish();
  OperatorSample s = input.poll( 1.0 );
  CHECK( s.levels_valid );
  CHECK( s.lx == 0.8f );

  // Open the write window: the record is now mid-write and must be refused.
  __atomic_store_n( &rec.shared()->seq, 1ull, __ATOMIC_RELEASE );
  s = input.poll( 1.002 );
  CHECK( !s.levels_valid );
  CHECK( s.lx == 0.0f );
  CHECK( s.ly == 0.0f );
  CHECK( s.buttons == 0 );
  CHECK( !s.frame.deadman );
  CHECK( !s.frame.arm );
}

// Deterministic torn-read coverage: hold the write window open, poll, and
// verify the reader refuses to accept anything.  A spinning writer rarely
// collides with a poll, so this is the only way to pin the rejection branch.
void testWriterInProgressIsNeverAccepted() {
  SharedRecord rec( "ula_test_operator_inprogress" );
  CHECK( rec.ok() );
  CHECK( rec.prepare() );

  OperatorSnapshotInput input;
  std::string error;
  CHECK( input.attach( "ula_test_operator_inprogress", &error ) );

  OperatorSnapshotWire* w = rec.wire();
  fillFrame( w, 1, 1 );

  // Publish one good record so a baseline is accepted.
  rec.publish();
  OperatorSample s = input.poll( 1.0 );
  CHECK( s.levels_valid );
  const std::uint64_t torn_before = input.tornReads();

  // Open the window by hand and leave it open, with a half-written body.
  OperatorSnapshotWire* shared = rec.shared();
  __atomic_store_n( &shared->seq, 1ull, __ATOMIC_RELEASE );  // odd: in progress
  shared->lx = 0.9f;  // half of a new record; the rest is still the old one

  for ( int i = 0; i < 5; ++i ) {
    s = input.poll( 1.1 + 0.002 * i );
    CHECK( !s.levels_valid );          // never accept a record mid-write
    CHECK( !s.frame.new_frame );       // and never fabricate a new frame
  }
  CHECK( input.tornReads() > torn_before );  // the rejection was counted

  // Complete the record: the very next poll must accept the whole thing.
  fillFrame( w, 1, 2 );
  rec.publish();
  s = input.poll( 2.0 );
  CHECK( s.levels_valid );
  CHECK( s.frame.new_frame );
  CHECK( s.frame.sequence == 2u );
  CHECK( s.lx == 0.0f );  // the completed record's own value, not the 0.9
}

// A writer thread publishes two fully distinct records, A and B, as fast as
// it can while the reader polls.  Every accepted sample must be internally
// consistent with exactly one of them: a mix of A and B means the seqlock let
// a torn record through, which is the one failure this layer must never have.
void testConcurrentWriterNeverYieldsAMixedRecord() {
  SharedRecord rec( "ula_test_operator_torn" );
  CHECK( rec.ok() );
  CHECK( rec.prepare() );

  OperatorSnapshotInput input;
  std::string error;
  CHECK( input.attach( "ula_test_operator_torn", &error ) );

  std::atomic<bool> stop{false};
  std::thread writer( [&] {
    std::uint64_t seq = 0;
    bool is_a = true;
    while ( !stop.load( std::memory_order_relaxed ) ) {
      OperatorSnapshotWire* w = rec.wire();
      w->magic = kOperatorSnapshotMagic;
      w->version = kOperatorSnapshotVersion;
      w->flags = kSnapshotPresent | kSnapshotReaderAlive | kSnapshotStateFresh;
      w->session = 1;
      w->sequence = ++seq;
      // Record A carries a positive level set, record B its negation, so any
      // field taken from the other record is detectable.
      const float sign = is_a ? 1.0f : -1.0f;
      w->t = is_a ? 10.0 : 20.0;
      w->lx = 0.25f * sign;
      w->ly = 0.50f * sign;
      w->rx = 0.75f * sign;
      w->ry = 1.00f * sign;
      // Triggers must stay within [0,1] to count as sane, so they are fixed;
      // the four sticks carry the A/B distinction.
      w->l2 = 0.0f;
      w->r2 = 0.0f;
      w->buttons = is_a ? static_cast< std::uint16_t >( kRemoteBtnR1 )
                        : static_cast< std::uint16_t >( kRemoteBtnA );
      rec.publish();
      is_a = !is_a;
      // A real feeder publishes at ~100 Hz; pacing the writer keeps readable
      // windows between writes so this test measures torn-read rejection,
      // not a permanently-busy writer.
      std::this_thread::sleep_for( std::chrono::microseconds( 20 ) );
    }
  } );

  std::size_t accepted = 0;
  std::size_t mixed = 0;
  double now = 0.0;
  while ( now < 0.30 ) {
    now += 0.002;
    // Real time too: `now` is the controller's clock, but without wall-clock
    // pacing this loop finishes in a millisecond and outruns the writer.
    std::this_thread::sleep_for( std::chrono::microseconds( 200 ) );
    const OperatorSample s = input.poll( now );
    if ( !s.levels_valid ) continue;
    ++accepted;
    // Record A is the one whose levels are all positive.
    const bool a = s.lx > 0.0f;
    const bool consistent =
        a ? ( s.lx > 0.0f && s.ly > 0.0f && s.rx > 0.0f && s.ry > 0.0f )
          : ( s.lx < 0.0f && s.ly < 0.0f && s.rx < 0.0f && s.ry < 0.0f );
    if ( !consistent ) ++mixed;
  }
  stop.store( true, std::memory_order_relaxed );
  writer.join();

  std::printf( "  concurrent writer: %zu accepted, %zu mixed, %llu torn reads\n",
               accepted, mixed,
               (unsigned long long)input.tornReads() );
  CHECK( accepted > 0 );
  CHECK( mixed == 0 );
}

void testLegalTransitionGate() {
  using M = OperatorMode;
  // Legal single steps.
  CHECK( operatorStepAllowed( M::Passive, M::StandUp ) );
  CHECK( operatorStepAllowed( M::StandUp, M::BalanceStand ) );
  CHECK( operatorStepAllowed( M::BalanceStand, M::Locomotion ) );
  // Idempotent.
  CHECK( operatorStepAllowed( M::Locomotion, M::Locomotion ) );
  // PASSIVE is always reachable (fault fallback).
  CHECK( operatorStepAllowed( M::Locomotion, M::Passive ) );
  CHECK( operatorStepAllowed( M::RlLocomotion, M::Passive ) );
  // Skips and reverse steps are rejected.
  CHECK( !operatorStepAllowed( M::Passive, M::Locomotion ) );
  CHECK( !operatorStepAllowed( M::Passive, M::BalanceStand ) );
  CHECK( !operatorStepAllowed( M::StandUp, M::Locomotion ) );
  CHECK( operatorStepAllowed( M::BalanceStand, M::Passive ) );
  CHECK( !operatorStepAllowed( M::Locomotion, M::BalanceStand ) );
  CHECK( !operatorStepAllowed( M::Locomotion, M::RlLocomotion ) );
  // The RL line is refused until its modules are wired.
  CHECK( !operatorStepAllowed( M::BalanceStand, M::RlLocomotion ) );
  CHECK( operatorStepAllowed( M::BalanceStand, M::RlLocomotion, true ) );
}

// ---------------------------------------------------------------------------

OperatorPlantInput healthyPlant() {
  OperatorPlantInput p;
  p.state_valid = true;
  p.standup_pose_reached = true;
  p.height = 0.30;
  p.roll = 0.02;
  p.pitch = 0.03;
  p.v_body = 0.01;
  p.omega_body = 0.02;
  p.driver_fresh = true;
  p.estop_flags = 0;
  return p;
}

void testPlantMonitorRequiresSensedStandup() {
  OperatorPlantMonitor monitor;
  OperatorPlantInput p = healthyPlant();

  // Pose reached, but the Supervisor has not requested stand-up yet.
  PlantObservation o = monitor.update( 0.0, p, false, false );
  CHECK( o.healthy );
  CHECK( !o.standup_complete );

  // Requested: completion needs a measured pose and a dwell.
  o = monitor.update( 1.0, p, true, false );
  CHECK( !o.standup_complete );
  o = monitor.update( 1.2, p, true, false );
  CHECK( !o.standup_complete );
  o = monitor.update( 1.4, p, true, false );
  CHECK( o.standup_complete );

  // The height gate is part of "risen": a pose flag without a measurably
  // up body must not complete the handoff, however long it dwells.
  p = healthyPlant();
  p.height = 0.06;  // still lying down
  for (int i = 0; i < 50; ++i) {
    o = monitor.update( 2.0 + 0.02 * i, p, true, false );
    CHECK( !o.standup_complete );
  }

  // Leaving stand-up clears the completion, so a later gait handoff cannot
  // rely on a stale one.
  o = monitor.update( 1.5, p, false, false );
  CHECK( !o.standup_complete );
}

void testPlantMonitorRejectsUnhealthyAndTilted() {
  OperatorPlantMonitor monitor;
  OperatorPlantInput p = healthyPlant();

  p.driver_fresh = false;
  PlantObservation o = monitor.update( 0.0, p, true, true );
  CHECK( !o.healthy );
  CHECK( !o.balance_settled );

  p = healthyPlant();
  p.estop_flags = 1u;
  o = monitor.update( 0.1, p, true, true );
  CHECK( !o.healthy );

  p = healthyPlant();
  p.roll = 1.0;  // beyond standup_max_tilt
  o = monitor.update( 0.2, p, true, true );
  CHECK( o.healthy );
  CHECK( !o.balance_settled );
  o = monitor.update( 1.0, p, true, false );
  CHECK( !o.standup_complete );

  // A pose that is not reached holds completion off regardless of time.
  p = healthyPlant();
  p.standup_pose_reached = false;
  for (int i = 0; i < 50; ++i) {
    o = monitor.update( 5.0 + 0.02 * i, p, true, false );
    CHECK( !o.standup_complete );
  }

  // Balance also requires the measured motion to be small.
  p = healthyPlant();
  p.v_body = 0.9;
  o = monitor.update( 1.1, p, false, true );
  CHECK( !o.balance_settled );
  p.v_body = 0.01;
  o = monitor.update( 1.2, p, false, true );
  CHECK( o.balance_settled );
}

void testPlantMonitorAdvancesItsOwnSequence() {
  OperatorPlantMonitor monitor;
  OperatorPlantInput p = healthyPlant();
  const PlantObservation a = monitor.update( 0.0, p, false, false );
  const PlantObservation b = monitor.update( 0.002, p, false, false );
  CHECK( b.sequence == a.sequence + 1u );
  CHECK( b.time > a.time );
}

}  // namespace

int main() {
  testSnapshotNameValidation();
  testMissingObjectFailsClosed();
  testMalformedAndInvalidRecordsFailClosed();
  testCachedTicksDoNotExtendValidity();
  testNewSessionIsANewFrame();
  testSnapshotDrivesArbiterOneLegalStepAtATime();
  testUnreadableTickCarriesNoStaleLevels();
  testWriterInProgressIsNeverAccepted();
  testConcurrentWriterNeverYieldsAMixedRecord();
  testLegalTransitionGate();
  testPlantMonitorRequiresSensedStandup();
  testPlantMonitorRejectsUnhealthyAndTilted();
  testPlantMonitorAdvancesItsOwnSequence();

  if ( g_failures ) {
    std::printf( "operator input: %d check(s) failed\n", g_failures );
    return 1;
  }
  std::printf( "operator input: all checks passed\n" );
  return 0;
}
