/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLCTGAITSCHEDULER_HH
#define QUADRUPED_MDLCTGAITSCHEDULER_HH

#include "control/ControlMessages.hh"
#include "control/core/gait.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define CTGAITSCHEDULER_NAME "MdlCtGaitScheduler"

class MdlControlParams;
class MdlStateEstimator;

class MdlCtGaitScheduler : public rtcore::Module {
 public:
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
  void reset_();

  MdlControlParams* _control_params = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;
  float _phase_delta_input = ula::core::kDefaultPhaseDelta;
  bool _has_schedule = false;
  GaitSchedule _last_schedule{};
  Vec4<float> _contact_phase_vec = Vec4<float>::Zero();

  float control_dt_{0.002f};
  ula::core::GaitState state_{};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLCTGAITSCHEDULER_HH
