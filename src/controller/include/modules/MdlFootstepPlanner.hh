/*
 * Copyright (C) 2026 Ömer Tarık Banuş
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
class MdlWBIC;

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

 private:
  void resolveModules_();
  void reset_();
  void loadConfig_();
  void updateGround_(const GaitSchedule& gait,
                     const std::array<Eigen::Vector3f, kNumLegs>& foot_world);
  void updateBump_(const GaitSchedule& gait, const Vec3<float>& rpy);

  MdlCtGaitScheduler* _gait_scheduler = nullptr;
  MdlLegController* _leg_controller_module = nullptr;
  MdlStateEstimator* _state_estimator = nullptr;
  MdlWBIC* _wbic = nullptr;

  RlDesiredVelocity _desired{};
  bool _has_desired = false;
  FootstepResiduals _residuals{};
  bool _has_residuals = false;
  FootstepTargets _targets{};
  bool _has_targets = false;

  // Slope of the ground (see FootstepTargets), kept between control ticks, and
  // the centre of the current stance feet, a point on that ground.
  bool _follow_ground = false;
  Eigen::Vector2f _ground_slope = Eigen::Vector2f::Zero();
  Eigen::Vector3f _stance_center = Eigen::Vector3f::Zero();

  // Bump reflex: the share of its time left (see FootstepTargets) and the
  // trunk's pitch, smoothed.
  bool _bump_reflex = false;
  float _bump = 0.0f;
  float _pitch = 0.0f;

  std::array<float, kNumLegs> prev_contact_state_{{1.f, 1.f, 1.f, 1.f}};
  std::array<FootSwingTrajectory<float>, kNumLegs> swing_traj_{};
};

}  // namespace quadruped

#endif  // QUADRUPED_MDLFOOTSTEPPLANNER_HH
