/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef OPERATOR_SNAPSHOT_INPUT_HH
#define OPERATOR_SNAPSHOT_INPUT_HH

#include <cstdint>
#include <string>

#include "core/RemoteState.hh"
#include "supervisor/OperatorModeArbiter.hh"
#include "supervisor/OperatorSnapshot.hh"

namespace quadruped {

/** \brief Arbiter frame plus the decoded levels for MdlDesiredState.
 *
 * The arbiter deliberately takes only the level predicates it needs; the
 * motion command path needs the analog sticks too.  Both come from the same
 * single snapshot read, so there is no second transport or second decode.
 */
struct OperatorSample {
  OperatorFrame frame{};
  bool levels_valid = false;
  float lx = 0.0f;
  float ly = 0.0f;
  float rx = 0.0f;
  float ry = 0.0f;
  float l2 = 0.0f;
  float r2 = 0.0f;
  std::uint16_t buttons = 0;
};

/** \brief Turns the single shared snapshot into one operator sample per tick.
 *
 * The adapter owns no safety state.  It only translates presence/freshness
 * metadata and decoded levels into the arbiter's input contract:
 *
 *  - A changed `session`/`sequence` is a newly received sample
 *    (`new_frame = true`).  Its timestamp is the local control-clock instant
 *    at which it was observed; the source timestamp remains in the snapshot
 *    for diagnostics.  Both sides are in the same container, and the
 *    session/sequence pair, not a cross-process clock, is what detects
 *    replay.
 *  - Repeating the same record on later ticks is a cached tick
 *    (`new_frame = false`, unchanged session/sequence/timestamp).  It never
 *    advances the liveness clock and its `fresh` flag expires after
 *    `input_timeout_s`.  This is the property that makes control-rate polls
 *    unable to extend input validity.
 *  - A malformed/torn read, a missing object and an explicitly invalid
 *    record all produce no usable levels.  There is no fallback and no
 *    synthesized press.
 */
struct OperatorSnapshotInputConfig {
  // Keep at or below the decoder's own level-freshness timeout.  The value
  // is validated by the module; this adapter only applies it.
  double input_timeout_s = 0.10;
  // Sticks are already deadzoned by the decoder; this only absorbs float
  // round-off from the shared-memory copy.
  float stick_neutral_epsilon = 1.0e-6f;
  // Same threshold as joystick_input.DEFAULT_TRIGGER_THRESHOLD.
  float trigger_threshold = 0.5f;
};

class OperatorSnapshotInput {
 public:
  explicit OperatorSnapshotInput(
      const OperatorSnapshotInputConfig& config = OperatorSnapshotInputConfig())
      : config_(config) {}

  OperatorSnapshotInput(const OperatorSnapshotInput&) = delete;
  OperatorSnapshotInput& operator=(const OperatorSnapshotInput&) = delete;

  bool attach(const std::string& name, std::string* error) {
    return _reader.attach(name, error);
  }
  bool attached() const { return _reader.attached(); }
  void close() { _reader.close(); }

  /** \brief Install a validated configuration and clear all adapter state.
   *
   * Called once before the first attach; it never changes a live stream.
   */
  void reset(const OperatorSnapshotInputConfig& config) {
    config_ = config;
    _reader.close();
    _last_read = OperatorSnapshotRead{};
    _cached = OperatorSample{};
    _have_last = false;
    _last_session = 0;
    _last_sequence = 0;
    _last_accept_wall = -1.0;
    _received_frames = 0;
  }

  /** \brief Poll once at the control rate; returns the operator sample. */
  OperatorSample poll(double now);

  /** \brief True only while levels may be used for motion.
   *
   * This is the conjunction the arbiter itself enforces for motion: fresh,
   * deadman held, no stop chord and no passive request.  It does not arm or
   * authorize anything; MdlDesiredState uses it to zero stick commands when
   * the operator link is not usable.
   */
  static bool motionAllowed(const OperatorSample& sample) {
    return sample.levels_valid && sample.frame.fresh &&
           sample.frame.deadman && !sample.frame.stop &&
           !sample.frame.passive;
  }

  std::uint64_t receivedFrames() const { return _received_frames; }
  std::uint64_t tornReads() const { return _reader.tornReads(); }
  std::uint64_t reads() const { return _reader.reads(); }
  double lastAcceptWall() const { return _last_accept_wall; }
  const OperatorSnapshotRead& lastRead() const { return _last_read; }

 private:
  OperatorSnapshotInputConfig config_;
  OperatorSnapshotReader _reader;
  OperatorSnapshotRead _last_read{};
  OperatorSample _cached{};
  bool _have_last = false;
  std::uint64_t _last_session = 0;
  std::uint64_t _last_sequence = 0;
  double _last_accept_wall = -1.0;
  std::uint64_t _received_frames = 0;
};

}  // namespace quadruped

#endif  // OPERATOR_SNAPSHOT_INPUT_HH
