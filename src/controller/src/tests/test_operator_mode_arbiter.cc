/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

/** \file test_operator_mode_arbiter.cc
 *
 * Unit tests for the pure operator mode arbiter
 * (include/supervisor/OperatorModeArbiter.hh). No DDS, motor, policy or
 * platform dependency: the test drives decoded frames, cached samples and
 * plant samples on a virtual clock and pins the acceptance-path invariants.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "supervisor/OperatorModeArbiter.hh"

using namespace quadruped;

namespace {

int g_failures = 0;

#define CHECK( cond )                                             \
  do {                                                            \
    if ( !( cond ) ) {                                            \
      ++g_failures;                                               \
      std::printf( "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond );\
    }                                                             \
  } while ( 0 )

OperatorArbiterConfig testConfig() {
  OperatorArbiterConfig c;
  c.input_timeout_s = 0.10;
  c.plant_timeout_s = 0.10;
  c.release_dwell_s = 0.20;
  c.settle_dwell_s = 0.25;
  c.resync_dwell_s = 0.15;
  c.max_future_skew_s = 0.05;
  return c;
}

// Virtual-clock rig: one control tick advances wall time and plant time.
// `step()` delivers a newly received sample (new sequence/timestamp);
// `cached()` repeats the last sample with new_frame=false, as the decoder
// does on ticks between DDS arrivals. Fields are public so tests can inject
// faults and sampling edge cases.
class Rig {
 public:
  explicit Rig(double dt = 0.01) : arb(testConfig()), dt_(dt) {
    input_.fresh = true;
    input_.new_frame = true;
    input_.deadman = true;
    input_.sticks_neutral = true;
    plant_.healthy = true;
    plant_.standup_complete = false;
    plant_.balance_settled = true;
  }

  OperatorCommand step( bool fresh = true, bool restamp = true,
                        bool advance_seq = true ) {
    now_ += dt_;
    if ( advance_seq ) input_.sequence = ++input_seq_;
    if ( restamp ) input_.timestamp = now_;
    input_.fresh = fresh;
    input_.new_frame = true;
    return tickPlant();
  }

  OperatorCommand cached( bool fresh = true ) {
    now_ += dt_;
    input_.fresh = fresh;
    input_.new_frame = false;
    return tickPlant();
  }

  void release() {
    input_.arm = false;
    input_.passive = false;
    input_.stop = false;
    input_.sticks_neutral = true;
  }

  void holdNeutral( double seconds ) {
    release();
    const double end = now_ + seconds;
    do {
      step();
    } while ( now_ + 1e-12 < end );
  }

  void pressArm() {
    input_.arm = true;
    input_.deadman = true;
    input_.sticks_neutral = true;
    input_.stop = false;
    input_.passive = false;
  }

  void noInputFor( double seconds ) {
    release();
    const double end = now_ + seconds;
    do {
      cached( false );
    } while ( now_ + 1e-12 < end );
  }

  void reconnect( std::uint64_t first_seq, std::uint64_t session ) {
    // The first reconnect sample carries first_seq; call
    // step(..., advance_seq=false) for that one.
    input_.session = session;
    input_seq_ = first_seq;
    input_.sequence = first_seq;
    release();
  }

  OperatorModeArbiter arb;
  OperatorFrame input_;
  PlantObservation plant_;
  OperatorCommand last;
  bool advance_plant_time = true;
  double now_ = 0.0;
  std::uint64_t input_seq_ = 0;
  std::uint64_t plant_seq_ = 0;

 private:
  OperatorCommand tickPlant() {
    plant_.sequence = ++plant_seq_;
    if ( advance_plant_time ) plant_.time += dt_;
    last = arb.update( now_, input_, plant_ );
    return last;
  }

  double dt_;
};

// Starts from any passive state. A latched state needs one edge to clear the
// latch (armed PASSIVE) and a separate edge to request STAND_UP; an already
// unlatched PASSIVE needs only the latter.
OperatorCommand toStandUp( Rig& r ) {
  r.holdNeutral( 0.25 );
  r.pressArm();
  OperatorCommand c = r.step();
  if ( c.mode != OperatorMode::StandUp ) {
    r.holdNeutral( 0.25 );
    r.pressArm();
    c = r.step();
  }
  return c;
}

OperatorCommand toBalanceStand( Rig& r ) {
  toStandUp( r );
  r.plant_.standup_complete = true;
  r.holdNeutral( 0.25 );
  r.pressArm();
  return r.step();
}

OperatorCommand toLocomotion( Rig& r ) {
  toBalanceStand( r );
  r.holdNeutral( 0.32 );
  r.pressArm();
  return r.step();
}

// ---------------------------------------------------------------------------

void testStartsDisarmedAndHasNoScriptedFallback() {
  Rig r;
  // No newly received frame at all: plant is healthy and advancing, but the
  // arbiter must stay disarmed forever. Nothing auto-advances.
  for ( int i = 0; i < 100; ++i ) {
    OperatorCommand c = r.cached( false );
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.damping );
    CHECK( c.latched );
    CHECK( !c.armed );
    CHECK( c.latch == OperatorLatch::Startup );
    CHECK( c.owner == CommandOwner::OperatorArbiter );
  }

  // Neutral, fresh frames without an arm edge also never advance.
  Rig r2;
  for ( int i = 0; i < 100; ++i ) {
    OperatorCommand c = r2.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.owner == CommandOwner::OperatorArbiter );
  }
}

void testStartupArmReturnsArmedPassiveWithNoActiveOutput() {
  Rig r;
  r.holdNeutral( 0.25 );
  r.pressArm();
  OperatorCommand c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.damping );
  CHECK( !c.latched );
  CHECK( c.armed );
  CHECK( c.latch == OperatorLatch::None );

  // Holding the arm button does not create another edge: still armed
  // PASSIVE, not STAND_UP.
  for ( int i = 0; i < 10; ++i ) {
    c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.damping );
    CHECK( !c.latched );
  }

  // A separate release+dwell+fresh edge requests STAND_UP.
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );
  CHECK( !c.latched );
  CHECK( !c.damping );
}

void testArmNeedsReleaseDwellAndDeadman() {
  Rig r;
  // Pressing arm immediately fails: no neutral/release dwell.
  r.pressArm();
  OperatorCommand c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( !c.armed );

  // Enough neutral dwell, but no deadman: still rejected.
  r.holdNeutral( 0.25 );
  r.pressArm();
  r.input_.deadman = false;
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );

  // Release again, dwell, and press with the deadman held: this only clears
  // the latch. It must not request an active mode.
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.damping );
  CHECK( !c.latched );
  CHECK( c.armed );

  // Separate edge requests STAND_UP.
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );

  // Holding the arm button is not a new edge: no skip to BALANCE_STAND.
  for ( int i = 0; i < 10; ++i ) {
    c = r.step();
    CHECK( c.mode == OperatorMode::StandUp );
  }
}

void testRearmAfterFaultIsTwoEdgesAndNeverResumesGait() {
  Rig r;
  OperatorCommand c = toStandUp( r );
  CHECK( c.mode == OperatorMode::StandUp );

  // A stop while active latches damping.
  r.input_.stop = true;
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.latch == OperatorLatch::Stop );

  // First deliberate edge after the fault only clears the latch and returns
  // to armed PASSIVE with damping.
  r.holdNeutral( 0.30 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.damping );
  CHECK( !c.latched );
  CHECK( c.armed );

  // A further release+dwell+fresh edge requests STAND_UP, never a gait.
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );
}

void testFaultCoincidingWithArmProducesNoActiveOutput() {
  // Stop + arm while latched: fault wins, latch stays, no arming.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.input_.stop = true;
    OperatorCommand c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.damping );
    CHECK( c.latched );
    CHECK( !c.armed );
    CHECK( c.latch == OperatorLatch::Stop );
  }

  // Plant fault + arm while latched: same.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.plant_.healthy = false;
    OperatorCommand c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.damping );
    CHECK( c.latched );
    CHECK( !c.armed );
    CHECK( c.latch == OperatorLatch::PlantFault );
  }

  // Missing deadman + arm while latched: the edge is rejected; no clear.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.input_.deadman = false;
    OperatorCommand c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( !c.armed );
  }

  // A fault on the *second* edge (the one requesting STAND_UP) wins too.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    OperatorCommand c = r.step();
    CHECK( !c.latched );  // latch cleared into armed PASSIVE
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.plant_.healthy = false;
    c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.latch == OperatorLatch::PlantFault );
    CHECK( !c.armed );
  }
}

void testLegalSequenceAndExplicitStandupCompletion() {
  Rig r;
  // Even a gait request on the first active edge must go through STAND_UP.
  r.input_.gait = OperatorGait::RlLocomotion;
  OperatorCommand c = toStandUp( r );
  CHECK( c.mode == OperatorMode::StandUp );

  // Stand-up completion is an explicit plant signal: an early edge is
  // refused even after a full release dwell.
  r.plant_.standup_complete = false;
  r.holdNeutral( 0.30 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );

  // The signal is present, but the release dwell is too short.
  r.plant_.standup_complete = true;
  r.holdNeutral( 0.10 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );

  // Full release dwell + completion: one legal step to BALANCE_STAND.
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::BalanceStand );

  // Release dwell is satisfied, but the settled balance dwell is not yet
  // (release 0.22 s < settle 0.25 s): handoff is refused.
  r.holdNeutral( 0.22 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::BalanceStand );

  // Full settled neutral balance: legal handoff to the requested gait.
  r.holdNeutral( 0.32 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::RlLocomotion );

  // Direct gait switching is rejected: request the other gait, release and
  // press arm repeatedly; the active gait never changes behind the operator.
  r.input_.gait = OperatorGait::Locomotion;
  for ( int i = 0; i < 40; ++i ) {
    c = r.step();
    CHECK( c.mode == OperatorMode::RlLocomotion );
  }
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::RlLocomotion );
}

void testHandoffRequiresSettledNeutralBalance() {
  Rig r;
  OperatorCommand c = toBalanceStand( r );
  CHECK( c.mode == OperatorMode::BalanceStand );

  // Plant not settled: no handoff, even with an otherwise valid edge.
  r.plant_.balance_settled = false;
  r.holdNeutral( 0.32 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::BalanceStand );

  // Settled, but a non-neutral stick at the edge: no handoff.
  r.plant_.balance_settled = true;
  r.holdNeutral( 0.32 );
  r.pressArm();
  r.input_.sticks_neutral = false;
  c = r.step();
  CHECK( c.mode == OperatorMode::BalanceStand );

  // Settled, neutral, deliberate edge: handoff.
  r.holdNeutral( 0.32 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::Locomotion );
}

void testSimultaneousArmAndFaultsFaultWins() {
  // Stop + arm in the same frame: passive/latched, never an active mode.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.input_.stop = true;
    OperatorCommand c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.damping );
    CHECK( c.latch == OperatorLatch::Stop );

    // Neutral time alone does not clear the latch; the first edge clears
    // only to armed PASSIVE, and a second edge requests STAND_UP.
    r.holdNeutral( 0.30 );
    CHECK( r.last.mode == OperatorMode::Passive );
    CHECK( r.last.latched );
    r.pressArm();
    c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( !c.latched );
    CHECK( c.armed );
    r.holdNeutral( 0.25 );
    r.pressArm();
    c = r.step();
    CHECK( c.mode == OperatorMode::StandUp );
  }

  // Plant fault + arm in the same frame: same outcome.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.plant_.healthy = false;
    OperatorCommand c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.damping );
    CHECK( c.latch == OperatorLatch::PlantFault );
  }

  // Stop wins priority over a simultaneous plant fault.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.input_.stop = true;
    r.plant_.healthy = false;
    OperatorCommand c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latch == OperatorLatch::Stop );
  }

  // Deadman loss + advance edge from a non-passive mode: fault wins.
  {
    Rig r;
    toStandUp( r );
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.input_.deadman = false;
    OperatorCommand c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.latch == OperatorLatch::Deadman );
  }
}

void testStaleInputExpiresAndLatchesDamping() {
  Rig r;
  OperatorCommand c = toLocomotion( r );
  CHECK( c.mode == OperatorMode::Locomotion );

  // No newly received frames: after input_timeout the arbiter latches.
  r.noInputFor( 0.20 );
  c = r.last;
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.damping );
  CHECK( c.latch == OperatorLatch::InputExpired );

  // A frame that claims "fresh" but is older than the timeout is refused.
  r.release();
  r.pressArm();
  r.input_.timestamp = r.now_ - 0.20;
  c = r.step( true, false );
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( !c.input_accepted );
  CHECK( c.latch == OperatorLatch::InputExpired );
}

void testCachedTicksAreNotReplayAndDoNotResetDwell() {
  Rig r;
  r.holdNeutral( 0.25 );  // release dwell satisfied

  // A few cached ticks between new frames are not replay: input stays
  // accepted and the dwell is not reset.
  for ( int i = 0; i < 5; ++i ) {
    OperatorCommand c = r.cached();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.input_accepted );
    CHECK( c.latch != OperatorLatch::InputReplay );
  }

  // The first edge clears the startup latch; the cached ticks above did not
  // consume the neutral dwell.
  r.pressArm();
  OperatorCommand c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.damping );
  CHECK( !c.latched );
  CHECK( c.armed );

  // Cached ticks with arm still held create no second edge.
  for ( int i = 0; i < 5; ++i ) {
    c = r.cached();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( !c.latched );
  }

  // Build the next release dwell partly with cached ticks: 0.15 s new
  // frames + 0.06 s cached (< input timeout) then one fresh edge.
  r.release();
  r.holdNeutral( 0.15 );
  for ( int i = 0; i < 6; ++i ) {
    c = r.cached();
    CHECK( c.input_accepted );
    CHECK( c.mode == OperatorMode::Passive );
  }
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );
}

void testCachedTicksDoNotCountAsNewLiveness() {
  Rig r;
  r.holdNeutral( 0.05 );  // establish a live stream
  OperatorCommand c;
  // Repeating the cached sample keeps levels usable for a moment, but it
  // is not a new sample and cannot extend liveness indefinitely.
  for ( int i = 0; i < 15; ++i ) {
    c = r.cached( true );
  }
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.damping );
  CHECK( c.latch == OperatorLatch::InputExpired );
}

void testReplayAndNonMonotonicNewFramesAreRejected() {
  // Duplicate sequence number on a newly received sample.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    OperatorCommand c = r.step( true, true, false );  // same sequence again
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.damping );
    CHECK( c.latch == OperatorLatch::InputReplay );

    // Once the stream advances for resync + release dwell, the first edge
    // clears the latch to armed PASSIVE and a second edge requests STAND_UP.
    r.holdNeutral( 0.45 );
    r.pressArm();
    c = r.step();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( !c.latched );
    r.holdNeutral( 0.25 );
    r.pressArm();
    c = r.step();
    CHECK( c.mode == OperatorMode::StandUp );
  }

  // Frozen timestamp on a newly received sample: non-monotonic, rejected.
  {
    Rig r;
    toStandUp( r );
    r.holdNeutral( 0.25 );
    r.pressArm();
    OperatorCommand c = r.step( true, false, true );
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.latch == OperatorLatch::InputReplay );
  }

  // A timestamp beyond the future-skew limit is not trusted.
  {
    Rig r;
    r.holdNeutral( 0.25 );
    r.pressArm();
    r.input_.timestamp = r.now_ + 0.50;
    OperatorCommand c = r.step( true, false );
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.latch == OperatorLatch::InputReplay );
  }
}

void testReconnectSessionIsDistinctFromCachedRepeats() {
  Rig r;
  OperatorCommand c = toLocomotion( r );
  CHECK( c.mode == OperatorMode::Locomotion );

  // Disconnect: no newly received live samples, expiry latches damping.
  r.noInputFor( 0.20 );
  CHECK( r.last.mode == OperatorMode::Passive );
  CHECK( r.last.latched );
  CHECK( r.last.latch == OperatorLatch::InputExpired );

  // Reconnect with a new session and an arm edge in the very first sample:
  // session change wins over the edge and is not a cached repeat.
  r.reconnect( 1, 7 );
  r.pressArm();
  c = r.step( true, true, false );
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.damping );
  CHECK( !c.input_accepted );
  CHECK( !c.armed );
  CHECK( c.latch == OperatorLatch::InputSession );

  // Cached repeats of the new session during resync stay passive and are
  // not treated as fresh sequence progress.
  for ( int i = 0; i < 5; ++i ) {
    c = r.cached();
    CHECK( c.mode == OperatorMode::Passive );
    CHECK( c.latched );
    CHECK( c.latch == OperatorLatch::InputSession );
  }

  // Let the new session resynchronise and the controls dwell neutral. The
  // robot still stays passive; re-arm needs deliberate separate edges.
  r.release();
  r.holdNeutral( 0.45 );
  CHECK( r.last.mode == OperatorMode::Passive );
  CHECK( r.last.latched );

  // First edge clears to armed PASSIVE; second requests STAND_UP, never the
  // previous gait.
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( !c.latched );
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );
}

void testSameSessionRestartedCounterIsReplay() {
  Rig r;
  r.holdNeutral( 0.25 );
  // Restart the counter inside the same session and present a new frame.
  r.input_seq_ = 0;
  r.input_.sequence = 0;
  r.pressArm();
  OperatorCommand c = r.step( true, true, false );
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.latch == OperatorLatch::InputReplay );
}

void testPlantFaultRecoveryRequiresDeliberatePassiveRearm() {
  Rig r;
  OperatorCommand c = toLocomotion( r );
  CHECK( c.mode == OperatorMode::Locomotion );

  // Losing plant health latches damping immediately.
  r.plant_.healthy = false;
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.latch == OperatorLatch::PlantFault );

  // Health returning does not resume the gait: a deliberate edge clears the
  // latch to armed PASSIVE, and a second one requests STAND_UP.
  r.plant_.healthy = true;
  r.holdNeutral( 0.30 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( !c.latched );
  CHECK( c.damping );

  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );
}

void testFrozenPlantIsAFaultAndCannotSelfHealWhileFrozen() {
  Rig r;
  toStandUp( r );

  r.advance_plant_time = false;
  r.holdNeutral( 0.20 );
  OperatorCommand c = r.last;
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( c.latched );
  CHECK( c.latch == OperatorLatch::PlantFault );
  CHECK( !c.plant_healthy );

  // Still frozen: repeatedly resetting the resync window keeps it faulted.
  r.holdNeutral( 0.20 );
  CHECK( r.last.mode == OperatorMode::Passive );
  CHECK( r.last.latched );

  // Advancing again, then two deliberate edges: clear to armed PASSIVE,
  // then request STAND_UP.
  r.advance_plant_time = true;
  r.holdNeutral( 0.40 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::Passive );
  CHECK( !c.latched );
  r.holdNeutral( 0.25 );
  r.pressArm();
  c = r.step();
  CHECK( c.mode == OperatorMode::StandUp );
}

}  // namespace

int main() {
  testStartsDisarmedAndHasNoScriptedFallback();
  testStartupArmReturnsArmedPassiveWithNoActiveOutput();
  testArmNeedsReleaseDwellAndDeadman();
  testRearmAfterFaultIsTwoEdgesAndNeverResumesGait();
  testFaultCoincidingWithArmProducesNoActiveOutput();
  testLegalSequenceAndExplicitStandupCompletion();
  testHandoffRequiresSettledNeutralBalance();
  testSimultaneousArmAndFaultsFaultWins();
  testStaleInputExpiresAndLatchesDamping();
  testCachedTicksAreNotReplayAndDoNotResetDwell();
  testCachedTicksDoNotCountAsNewLiveness();
  testReplayAndNonMonotonicNewFramesAreRejected();
  testReconnectSessionIsDistinctFromCachedRepeats();
  testSameSessionRestartedCounterIsReplay();
  testPlantFaultRecoveryRequiresDeliberatePassiveRearm();
  testFrozenPlantIsAFaultAndCannotSelfHealWhileFrozen();

  if ( g_failures != 0 ) {
    std::printf( "%d check(s) failed\n", g_failures );
    return 1;
  }
  std::printf( "operator mode arbiter: all checks passed\n" );
  return 0;
}
