/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLCTGAITSCHEDULER_HH
#define QUADRUPED_MDLCTGAITSCHEDULER_HH

#include <array>

#include "control/ControlMessages.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define CTGAITSCHEDULER_NAME "MdlCtGaitScheduler"

class MdlControlParams;
class MdlStateEstimator;

class MdlCtGaitScheduler : public rtcore::Module {
 public:
  static constexpr int kNumLegs = 4;
  static constexpr float kDefaultPhaseDelta = 1.0f / 200.0f;
  static constexpr float kMaxPhaseDelta = 2.0f * kDefaultPhaseDelta;

  MdlCtGaitScheduler();
  ~MdlCtGaitScheduler() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  void setPhaseDelta(float delta);
  bool hasSchedule() const { return _has_schedule; }
  const GaitSchedule& gaitSchedule() const { return _last_schedule; }
  const Vec4<float>& contactPhase() const { return _contact_phase_vec; }

 private:
  static float wrapUnitInterval_(float value);
  void updateStates_();
  void reset_();

  MdlControlParams* _control_params = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;
  bool _has_phase_delta = false;
  float _phase_delta_input = kDefaultPhaseDelta;
  bool _has_schedule = false;
  GaitSchedule _last_schedule{};
  Vec4<float> _contact_phase_vec = Vec4<float>::Zero();

  float control_dt_{0.002f};
  float cycle_time_seconds_{0.08f};
  float time_into_cycle_{0.0f};
  float theta_{0.0f};

  std::array<float, kNumLegs> phase_offsets_{{0.0f, 0.5f, 0.5f, 0.0f}};
  std::array<float, kNumLegs> contact_durations_{{0.5f, 0.5f, 0.5f, 0.5f}};
  std::array<float, kNumLegs> swing_durations_{{0.5f, 0.5f, 0.5f, 0.5f}};

  std::array<float, kNumLegs> contact_state_{{1.f, 1.f, 1.f, 1.f}};
  std::array<float, kNumLegs> contact_phase_{{0.0f, 0.0f, 0.0f, 0.0f}};
  std::array<float, kNumLegs> swing_phase_{{0.f, 0.f, 0.f, 0.f}};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLCTGAITSCHEDULER_HH
