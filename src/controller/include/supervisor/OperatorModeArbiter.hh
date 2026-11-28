/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium, is
 * strictly prohibited.
 */

#ifndef OPERATOR_MODE_ARBITER_HH
#define OPERATOR_MODE_ARBITER_HH

#include <cmath>
#include <cstdint>

namespace quadruped {

/** \brief Modes the operator arbiter may command.
 *
 * Mirrors the SupervisorStateName values used by the controller, but keeps
 * this header independent of the module/solver stack so it stays a pure,
 * directly unit-testable state machine.
 */
enum class OperatorMode : std::uint8_t {
  Passive = 0,
  StandUp,
  BalanceStand,
  Locomotion,
  RlLocomotion,
};

/** \brief The two gait families the acceptance path can hand off to. */
enum class OperatorGait : std::uint8_t {
  Locomotion = 0,
  RlLocomotion,
};

/** \brief Why the arbiter is latched in its damping (passive) state.
 *
 * Values are ordered by priority: when several faults occur at once the
 * highest value is reported. None is only used after a deliberate re-arm.
 */
enum class OperatorLatch : std::uint8_t {
  None = 0,
  Startup,
  PlantFault,
  PlantExpired,
  InputExpired,
  InputSession,
  InputReplay,
  Deadman,
  Stop,
};

/** \brief The arbiter is the sole writer of the operator command. */
enum class CommandOwner : std::uint8_t {
  OperatorArbiter = 0,
};

/** \brief Timing and sanity limits for the arbiter.
 *
 * These are local to this state machine; they do not read or change the
 * hardware safety thresholds or the shared robot configuration.
 */
struct OperatorArbiterConfig {
  // No valid remote frame for this long -> damping latch.
  double input_timeout_s = 0.10;
  // No fresh/advancing plant sample for this long -> damping latch.
  double plant_timeout_s = 0.10;
  // All controls released and sticks neutral this long before an arm edge.
  double release_dwell_s = 0.30;
  // Settled, neutral balance this long before a gait handoff.
  double settle_dwell_s = 0.20;
  // A reconnected/replayed stream must advance this long before it is
  // trusted again (the latch still requires a deliberate re-arm after it).
  double resync_dwell_s = 0.25;
  // Timestamps further than this into the future are not trusted.
  double max_future_skew_s = 0.05;
};

/** \brief Decoded operator frame.
 *
 * Produced by the joystick decoder (owned by another slice); this arbiter
 * deliberately does not decode Unitree button bits or stick deadzones.
 * Fields are level values except that `arm` is edge detected here.
 *
 * Source identity and liveness are separate:
 *  - `session` is the decoder's source/boot session. A new session is a
 *    reconnect and must resynchronise; `sequence` and `timestamp` are only
 *    monotonic within one session.
 *  - `sequence` must advance strictly for every newly received sample in a
 *    session. A duplicate new sample is a replay, not a skipped tick.
 *  - `new_frame` is true only on the tick that delivers a newly received
 *    sample. Between arrivals the caller repeats the cached sample with
 *    `new_frame == false` and unchanged session/sequence/timestamp. Such a
 *    cached tick creates no edge, is not a replay, and does not reset the
 *    neutral/release or settle dwell.
 *  - `fresh` says the cached/latest sample is still live. While it remains
 *    live, cached ticks keep the input state usable; once no newly received
 *    live sample has arrived for the configured timeout, input expires.
 */
struct OperatorFrame {
  std::uint64_t session = 0;
  std::uint64_t sequence = 0;
  double timestamp = 0.0;
  bool fresh = false;
  bool new_frame = false;

  bool deadman = false;  // R1 held
  bool stop = false;     // L2+B (or the platform's stop input), level
  bool passive = false;  // B (stand down/passive request), level
  bool arm = false;      // A (deliberate arm/advance), level

  // Sticks have been decoded by the joystick layer and are inside the
  // configured deadzone. Motion-related buttons are reported separately.
  bool sticks_neutral = true;

  // Gait requested for the next balance -> gait handoff. Ignored while a
  // gait is already active (no direct gait switches).
  OperatorGait gait = OperatorGait::Locomotion;
};

/** \brief Minimal plant observation needed by the arbiter.
 *
 * `sequence` and `time` must advance strictly on every accepted update: a
 * frozen or replayed plant is a fault, not a healthy plant. `time` is the
 * plant's own monotonic state time (simulation time for the MuJoCo path);
 * wall-clock freshness is measured against the `now` passed to update().
 */
struct PlantObservation {
  std::uint64_t sequence = 0;
  double time = 0.0;
  bool healthy = false;
  // Explicit plant signal that stand-up has completed. The arbiter does not
  // infer completion from elapsed time.
  bool standup_complete = false;
  // Settled and neutral enough for a balance -> gait handoff.
  bool balance_settled = false;
};

/** \brief Single authoritative output of the arbiter. */
struct OperatorCommand {
  OperatorMode mode = OperatorMode::Passive;
  // True whenever the motors must be damped (passive/latched).
  bool damping = true;
  bool latched = true;
  OperatorLatch latch = OperatorLatch::Startup;
  bool input_accepted = false;
  bool plant_healthy = false;
  // True once the damping latch is clear. With mode == Passive this is the
  // armed-passive state (no active behavior, motors still damped).
  bool armed = false;
  OperatorGait gait = OperatorGait::Locomotion;
  CommandOwner owner = CommandOwner::OperatorArbiter;
};

/** \brief Pure operator mode arbiter for the isolated Go2/MuJoCo path.
 *
 * Invariants (covered by src/tests/test_operator_mode_arbiter.cc):
 *  - Starts disarmed in PASSIVE with damping latched.
 *  - Only accepted, fresh, strictly monotonic operator frames can change
 *    state. There is no timer-driven or scripted fallback.
 *  - The plant must be healthy and its sequence/time must advance.
 *  - A successful startup/re-arm edge clears the latch and returns to armed
 *    PASSIVE with damping; it never enters an active mode. A separate
 *    neutral/release-dwell + fresh arm edge requests STAND_UP.
 *  - Each advance edge moves at most one legal step:
 *    PASSIVE -> STAND_UP -> BALANCE_STAND -> gait.
 *  - STAND_UP -> BALANCE_STAND additionally requires the plant's explicit
 *    stand-up-complete signal; elapsed time is not used as a proxy.
 *  - BALANCE_STAND -> gait additionally needs a settled, neutral balance
 *    dwell. Gait-to-gait switches and mode skips are rejected.
 *  - Stop, deadman loss, input expiry/replay/reconnect and plant faults win
 *    over an arm edge in the same update, latch damping, and keep the
 *    arbiter passive. The latch clears only through a successful deliberate
 *    arm edge from PASSIVE, which leaves PASSIVE armed (not active); a
 *    further deliberate edge requests STAND_UP (never the old gait).
 *
 * The class owns all of its state and is deliberately non-copyable. The
 * integrator applies `OperatorCommand` as the sole mode source; it must not
 * merge it with scripted or automatic transitions.
 */
class OperatorModeArbiter {
 public:
  explicit OperatorModeArbiter(
      const OperatorArbiterConfig& config = OperatorArbiterConfig())
      : config_(config) {}

  OperatorModeArbiter(const OperatorModeArbiter&) = delete;
  OperatorModeArbiter& operator=(const OperatorModeArbiter&) = delete;

  /** \brief Advance the arbiter by one control tick.
   *
   * Call every tick. On ticks with no newly received remote sample, repeat
   * the cached frame with `new_frame == false` (and unchanged session,
   * sequence and timestamp) so liveness expiry is still observed without
   * mistaking the cached repeat for a replay. `now` must be non-decreasing.
   */
  OperatorCommand update(double now, const OperatorFrame& input,
                         const PlantObservation& plant) {
    faulted_this_tick_ = false;
    if (initialized_ && now < last_now_) {
      // A backwards caller clock cannot prove freshness; treat it as a
      // replayed link and require a resynchronising stream.
      latch(OperatorLatch::InputReplay);
    }
    last_now_ = now;
    initialized_ = true;

    if (have_input_ &&
        (now - last_input_wall_) > config_.input_timeout_s) {
      latch(OperatorLatch::InputExpired);
    }

    consumeInput(now, input);
    consumePlant(now, plant);

    // Release dwell must have been accumulated before this frame. An arm
    // press consumes it, so the next advance needs a fresh release.
    const bool release_ready = releaseDwellReady(now);

    // Balance handoff requires the plant to be settled and the operator to
    // have no motion request. The arm button itself is not motion.
    const bool handoff_neutral = input_accepted_ && input.sticks_neutral &&
                                 !input.stop && !input.passive;
    if (!latched_ && mode_ == OperatorMode::BalanceStand && plant_ok_ &&
        plant.balance_settled && handoff_neutral) {
      if (balance_settle_since_ < 0.0) balance_settle_since_ = now;
    } else {
      balance_settle_since_ = -1.0;
    }
    const bool balance_ready =
        balance_settle_since_ >= 0.0 &&
        (now - balance_settle_since_) >= config_.settle_dwell_s;

    // Input-driven faults are evaluated before any edge. Stop has the
    // highest priority; a deadman loss also wins over a simultaneous edge.
    if (input_accepted_) {
      if (input.stop) latch(OperatorLatch::Stop);
      if (!input.deadman && mode_ != OperatorMode::Passive) {
        latch(OperatorLatch::Deadman);
      }
    }

    if (!latched_ && input_accepted_ && input.passive) {
      // Deliberate stand-down: passive and damped, but not a fault latch.
      enter(OperatorMode::Passive);
    }

    if (!faulted_this_tick_ && input_accepted_ && arm_edge_) {
      const bool advance_ready =
          release_ready && plant_ok_ && input.deadman &&
          input.sticks_neutral && !input.stop && !input.passive;
      if (advance_ready) {
        if (latched_) {
          // Successful startup/re-arm: clear the latch and stay in armed
          // PASSIVE with damping. No active behavior is requested by this
          // edge; a separate release+dwell+fresh edge below starts StandUp.
          latched_ = false;
          latch_reason_ = OperatorLatch::None;
          enter(OperatorMode::Passive);
        } else if (mode_ == OperatorMode::Passive) {
          enter(OperatorMode::StandUp);
        } else if (mode_ == OperatorMode::StandUp &&
                   plant.standup_complete) {
          // Completion is an explicit plant signal; no elapsed-time proxy.
          enter(OperatorMode::BalanceStand);
        } else if (mode_ == OperatorMode::BalanceStand && balance_ready) {
          gait_ = (input.gait == OperatorGait::RlLocomotion)
                      ? OperatorGait::RlLocomotion
                      : OperatorGait::Locomotion;
          enter(gait_ == OperatorGait::RlLocomotion
                    ? OperatorMode::RlLocomotion
                    : OperatorMode::Locomotion);
        }
        // Locomotion/RL_LOCOMOTION ignore further arm edges: no direct
        // gait switch; the operator must stand down to PASSIVE first.
      }
    }

    // Track release for the next tick only after this tick's edge had a
    // chance to use the dwell accumulated by earlier frames.
    if (input_accepted_ && input.sticks_neutral && !input.stop &&
        !input.passive && !input.arm) {
      if (release_since_ < 0.0) release_since_ = now;
    } else {
      release_since_ = -1.0;
    }

    OperatorCommand out;
    out.mode = mode_;
    out.damping = (mode_ == OperatorMode::Passive);
    out.latched = latched_;
    out.latch = latch_reason_;
    out.input_accepted = input_accepted_;
    out.plant_healthy = plant_ok_;
    out.armed = !latched_;
    out.gait = gait_;
    out.owner = CommandOwner::OperatorArbiter;
    return out;
  }

  OperatorMode mode() const { return mode_; }
  bool latched() const { return latched_; }
  OperatorLatch latchReason() const { return latch_reason_; }

 private:
  // Input validation -------------------------------------------------------

  void consumeInput(double now, const OperatorFrame& in) {
    input_accepted_ = false;
    arm_edge_ = false;

    // A cached sample between newly received frames. It is not a replay:
    // reuse the cached levels, but do not create an edge and do not touch
    // the release/settle dwell timers. The contract is that the caller
    // repeats the last sample's identity unchanged with new_frame == false.
    if (!in.new_frame) {
      if (!in.fresh || !have_input_) return;
      if (in.session != input_session_ || in.sequence != last_input_seq_) {
        // A changed sample cannot be a cached repeat; treat the protocol
        // violation as unsafe rather than silently consuming it.
        latch(OperatorLatch::InputReplay);
        arm_prev_ = true;
        arm_seen_released_ = false;
        return;
      }
      if (input_resyncing_) return;
      if (!std::isfinite(in.timestamp) ||
          in.timestamp > now + config_.max_future_skew_s ||
          (now - in.timestamp) > config_.input_timeout_s) {
        return;
      }
      input_accepted_ = true;
      return;
    }

    // Newly received sample: establish liveness and source identity.
    if (!in.fresh) {
      arm_prev_ = true;
      arm_seen_released_ = false;
      return;
    }
    const bool timestamp_usable =
        std::isfinite(in.timestamp) &&
        in.timestamp <= now + config_.max_future_skew_s;
    if (!timestamp_usable) {
      latch(OperatorLatch::InputReplay);
      arm_prev_ = true;
      arm_seen_released_ = false;
      return;
    }
    if ((now - in.timestamp) > config_.input_timeout_s) {
      // The frame itself is stale even though it says "fresh".
      latch(OperatorLatch::InputExpired);
      arm_prev_ = true;
      arm_seen_released_ = false;
      return;
    }

    // A newly received live sample is the liveness heartbeat. Cached ticks
    // deliberately do not advance this timestamp.
    last_input_wall_ = now;

    if (!have_input_) {
      have_input_ = true;
      input_session_ = in.session;
      input_resyncing_ = false;
      last_input_seq_ = in.sequence;
      last_input_time_ = in.timestamp;
    } else if (in.session != input_session_) {
      // A new decoder/source session is a reconnect, not a monotonic
      // continuation: latch and require a resynchronising stream.
      latch(OperatorLatch::InputSession);
      input_session_ = in.session;
      input_resyncing_ = true;
      input_resync_since_ = now;
      last_input_seq_ = in.sequence;
      last_input_time_ = in.timestamp;
      arm_prev_ = true;
      arm_seen_released_ = false;
      return;
    } else if (in.sequence <= last_input_seq_ ||
               in.timestamp <= last_input_time_) {
      // Duplicate/replayed frame within the same session.
      latch(OperatorLatch::InputReplay);
      input_resyncing_ = true;
      input_resync_since_ = now;
      last_input_seq_ = in.sequence;
      last_input_time_ = in.timestamp;
      arm_prev_ = true;
      arm_seen_released_ = false;
      return;
    } else {
      last_input_seq_ = in.sequence;
      last_input_time_ = in.timestamp;
      if (input_resyncing_) {
        if ((now - input_resync_since_) < config_.resync_dwell_s) {
          arm_prev_ = true;
          arm_seen_released_ = false;
          return;
        }
        input_resyncing_ = false;
      }
    }

    input_accepted_ = true;
    // A deliberate edge needs a released frame observed on the accepted
    // stream. `arm_prev_` is forced true across rejected/stale frames above.
    arm_edge_ = in.arm && !arm_prev_ && arm_seen_released_;
    arm_prev_ = in.arm;
    if (!in.arm) arm_seen_released_ = true;
  }

  // Plant validation -------------------------------------------------------

  void consumePlant(double now, const PlantObservation& p) {
    plant_ok_ = false;
    if (!std::isfinite(p.time)) {
      latch(OperatorLatch::PlantFault);
      plant_resyncing_ = true;
      plant_resync_since_ = now;
      return;
    }

    if (!plant_have_) {
      plant_have_ = true;
      last_plant_seq_ = p.sequence;
      last_plant_time_ = p.time;
      last_plant_wall_ = now;
      if (!p.healthy) {
        latch(OperatorLatch::PlantFault);
        return;
      }
      plant_ok_ = true;
      return;
    }

    if ((now - last_plant_wall_) > config_.plant_timeout_s) {
      latch(OperatorLatch::PlantExpired);
      plant_resyncing_ = true;
      plant_resync_since_ = now;
      last_plant_seq_ = p.sequence;
      last_plant_time_ = p.time;
      last_plant_wall_ = now;
      return;
    }

    if (p.sequence <= last_plant_seq_ || p.time <= last_plant_time_) {
      // Frozen or replayed plant. Repeated identical samples keep resetting
      // the resync window, so a frozen stream can never become healthy.
      latch(OperatorLatch::PlantFault);
      plant_resyncing_ = true;
      plant_resync_since_ = now;
      last_plant_seq_ = p.sequence;
      last_plant_time_ = p.time;
      last_plant_wall_ = now;
      return;
    }

    last_plant_seq_ = p.sequence;
    last_plant_time_ = p.time;
    last_plant_wall_ = now;
    if (!p.healthy) {
      latch(OperatorLatch::PlantFault);
      return;
    }
    if (plant_resyncing_) {
      if ((now - plant_resync_since_) < config_.resync_dwell_s) return;
      plant_resyncing_ = false;
    }
    plant_ok_ = true;
  }

  // State helpers ----------------------------------------------------------

  bool releaseDwellReady(double now) const {
    return release_since_ >= 0.0 &&
           (now - release_since_) >= config_.release_dwell_s;
  }

  void enter(OperatorMode mode) {
    mode_ = mode;
    balance_settle_since_ = -1.0;
  }

  void latch(OperatorLatch reason) {
    faulted_this_tick_ = true;
    if (!latched_ || static_cast<int>(reason) >=
                         static_cast<int>(latch_reason_)) {
      latch_reason_ = reason;
    }
    latched_ = true;
    mode_ = OperatorMode::Passive;
    release_since_ = -1.0;
    balance_settle_since_ = -1.0;
    // A fault may happen while the arm is held; force a release on the
    // accepted stream before a new deliberate edge can arm again.
    arm_prev_ = true;
    arm_seen_released_ = false;
  }

  OperatorArbiterConfig config_;

  // Single source of mode state.
  OperatorMode mode_ = OperatorMode::Passive;
  OperatorGait gait_ = OperatorGait::Locomotion;
  bool latched_ = true;
  OperatorLatch latch_reason_ = OperatorLatch::Startup;
  bool initialized_ = false;
  double last_now_ = 0.0;

  // Operator link.
  bool have_input_ = false;
  bool input_accepted_ = false;
  bool input_resyncing_ = false;
  std::uint64_t input_session_ = 0;
  std::uint64_t last_input_seq_ = 0;
  double last_input_time_ = 0.0;
  double last_input_wall_ = 0.0;
  double input_resync_since_ = 0.0;
  bool arm_edge_ = false;
  bool arm_prev_ = true;
  bool arm_seen_released_ = false;
  double release_since_ = -1.0;

  // Plant link.
  bool plant_have_ = false;
  bool plant_ok_ = false;
  bool plant_resyncing_ = false;
  std::uint64_t last_plant_seq_ = 0;
  double last_plant_time_ = 0.0;
  double last_plant_wall_ = 0.0;
  double plant_resync_since_ = 0.0;

  // Settled handoff dwell.
  double balance_settle_since_ = -1.0;

  // True when the current tick produced a fault; no edge may win over it.
  bool faulted_this_tick_ = false;
};

}  // namespace quadruped

#endif  // OPERATOR_MODE_ARBITER_HH
