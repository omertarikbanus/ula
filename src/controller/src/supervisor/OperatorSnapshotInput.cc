/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#include "supervisor/OperatorSnapshotInput.hh"

#include <cmath>

namespace quadruped {

OperatorSample OperatorSnapshotInput::poll(double now) {
  OperatorSnapshotRead read;
  const bool copied = _reader.read(read);
  _last_read = read;

  if (!copied || !read.readable) {
    // Missing/torn/malformed: repeat the cached sample as a non-new, expired
    // sample.  Keeping the identity unchanged is essential: the arbiter
    // must not see a fabricated new frame or a fabricated replay.
    //
    // The levels are zeroed exactly as on an expired cached tick.  Every
    // consumer gates on `levels_valid` today, but handing out the previous
    // stick/button values behind a false flag is a trap for the next one --
    // and the buttons are logged unconditionally, so a dead link would
    // otherwise print stale button state.
    OperatorSample cached = _cached;
    cached.frame.new_frame = false;
    cached.frame.fresh = false;
    cached.levels_valid = false;
    cached.frame.deadman = false;
    cached.frame.stop = false;
    cached.frame.passive = false;
    cached.frame.arm = false;
    cached.frame.sticks_neutral = true;
    cached.lx = cached.ly = cached.rx = cached.ry = 0.0f;
    cached.l2 = cached.r2 = 0.0f;
    cached.buttons = 0;
    return cached;
  }

  const bool new_sample =
      !_have_last || read.session != _last_session ||
      read.sequence != _last_sequence;
  if (new_sample) {
    _have_last = true;
    _last_session = read.session;
    _last_sequence = read.sequence;
    ++_received_frames;

    OperatorSample sample;
    OperatorFrame& frame = sample.frame;
    frame.session = read.session;
    frame.sequence = read.sequence;
    // Local receipt time, monotonic on the controller clock.  The record's
    // own `t` is not used as an arbiter timestamp because it lives in the
    // feeder's clock domain; session+sequence carry replay detection.
    frame.timestamp = now;
    frame.new_frame = true;

    if (read.valid) {
      sample.levels_valid = true;
      sample.lx = read.lx;
      sample.ly = read.ly;
      sample.rx = read.rx;
      sample.ry = read.ry;
      sample.l2 = read.l2;
      sample.r2 = read.r2;
      sample.buttons = read.buttons;

      frame.fresh = true;
      frame.deadman = (read.buttons & kRemoteBtnR1) != 0;
      frame.stop = (read.buttons & (kRemoteBtnL2 | kRemoteBtnB)) ==
                   (kRemoteBtnL2 | kRemoteBtnB);
      frame.passive = (read.buttons & kRemoteBtnB) != 0;
      frame.arm = (read.buttons & kRemoteBtnA) != 0;
      const float e = config_.stick_neutral_epsilon;
      frame.sticks_neutral =
          std::fabs(read.lx) <= e && std::fabs(read.ly) <= e &&
          std::fabs(read.rx) <= e && std::fabs(read.ry) <= e &&
          read.l2 < config_.trigger_threshold &&
          read.r2 < config_.trigger_threshold;
      frame.gait = OperatorGait::Locomotion;  // MPC+WBIC slice only
      _last_accept_wall = now;
    } else {
      // Explicitly invalid (disconnect/dead reader/stale source): neutral
      // levels, no buttons, no motion.  The sequence still advances so this
      // is a new sample, not a cached repeat.
      frame.fresh = false;
      frame.sticks_neutral = true;
      _last_accept_wall = -1.0;
    }
    _cached = sample;
    return sample;
  }

  // Cached tick: same identity, no edge, no liveness advance.
  OperatorSample sample = _cached;
  sample.frame.new_frame = false;
  const bool within_timeout =
      _last_accept_wall >= 0.0 &&
      (now - _last_accept_wall) <= config_.input_timeout_s + 1.0e-9;
  sample.frame.fresh = _cached.frame.fresh && read.valid && within_timeout;
  sample.levels_valid = sample.frame.fresh;
  if (!sample.frame.fresh) {
    // A cached tick must never carry levels usable for motion once the
    // source or the local age says otherwise.
    sample.frame.deadman = false;
    sample.frame.stop = false;
    sample.frame.passive = false;
    sample.frame.arm = false;
    sample.frame.sticks_neutral = true;
    sample.lx = sample.ly = sample.rx = sample.ry = 0.0f;
    sample.l2 = sample.r2 = 0.0f;
  }
  return sample;
}

}  // namespace quadruped
