/*
 * Copyright (C) 2005-2025 Uluc Saranli. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_MDLFOOTSTEPPLANNER_HH
#define QUADRUPED_MDLFOOTSTEPPLANNER_HH

#include <array>

#include "controllers/FootSwingTrajectory.h"
#include "control/ControlMessages.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define FOOTSTEPPLANNER_NAME "MdlFootstepPlanner"

class MdlCtGaitScheduler;
class MdlLegController;
class MdlStateEstimator;

class MdlFootstepPlanner : public rtcore::Module {
 public:
  static constexpr int kNumLegs = 4;

  MdlFootstepPlanner();
  ~MdlFootstepPlanner() override = default;

  void init() override;
  void uninit() override;
  void activate() override;
  void deactivate() override;
  void update() override;

  void setDesiredVelocity(const RlDesiredVelocity& desired);
  void setFootstepResiduals(const FootstepResiduals& residuals);
  bool hasFootstepTargets() const { return _has_targets; }
  const FootstepTargets& footstepTargets() const { return _targets; }
  bool getFootstepTargets(FootstepTargets& out) const;

 private:
  void resolveModules_();
  void reset_();

  MdlCtGaitScheduler* _gait_scheduler = nullptr;
  MdlLegController* _leg_controller_module = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;

  RlDesiredVelocity _desired{};
  bool _has_desired = false;
  FootstepResiduals _residuals{};
  bool _has_residuals = false;
  FootstepTargets _targets{};
  bool _has_targets = false;

  std::array<float, kNumLegs> prev_contact_state_{{1.f, 1.f, 1.f, 1.f}};
  std::array<FootSwingTrajectory<float>, kNumLegs> swing_traj_{};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLFOOTSTEPPLANNER_HH
