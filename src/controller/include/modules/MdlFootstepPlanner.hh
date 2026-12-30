/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_MDLFOOTSTEPPLANNER_HH
#define QUADRUPED_MDLFOOTSTEPPLANNER_HH

#include "control/ControlMessages.hh"
#include "control/core/footsteps.hh"
#include "rtcore/Module.hh"

namespace quadruped {

#define FOOTSTEPPLANNER_NAME "MdlFootstepPlanner"

class MdlCtGaitScheduler;
class MdlLegController;
class MdlStateEstimator;
class MdlWBIC;

class MdlFootstepPlanner : public rtcore::Module {
 public:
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

 private:
  void resolveModules_();
  void reset_();
  void loadConfig_();

  MdlCtGaitScheduler* _gait_scheduler = nullptr;
  MdlLegController* _leg_controller_module = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;
  MdlWBIC* _wbic = nullptr;

  // Set by the command source; zero until then.
  RlDesiredVelocity _desired{};
  FootstepResiduals _residuals{};
  FootstepTargets _targets{};
  bool _has_targets = false;

  ula::core::FootstepConfig _config{};
  ula::core::FootstepState _state{};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLFOOTSTEPPLANNER_HH
