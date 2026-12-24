/*
 * Copyright (C) 2026 Ömer Tarık Banuş
 */

#ifndef QUADRUPED_CONTROLPARAMS_HH
#define QUADRUPED_CONTROLPARAMS_HH

#include "estimators/StateEstimatorTypes.hh"

namespace quadruped {

/**
 * @brief MIT controller parameters ported from Cheetah defaults.
 */
struct MIT_UserParameters {
  double cmpc_gait = 9.0;
  double cmpc_x_drag = 3.0;
  // 1 = run the dense ConvexMPC QP solve on a worker thread so a slow solve
  // can never stall the 500 Hz control loop (the published solution is
  // applied at most one control tick later, against a dtMPC-long hold).
  // 0 = legacy synchronous solve inside the control tick.
  double cmpc_async_solve = 1.0;
  double use_wbc = 1.0;
  double cmpc_bonus_swing = 0.0;

  // SHARED. Coulomb friction coefficient assumed by the WBIC contact cone and
  // the convex-MPC force constraints. Held at 75% of the simulator's 0.6 so
  // the controllers keep a margin against an uncertain surface.
  double contact_mu = 0.45;

  // SHARED. Commanded trunk height in metres. Both the convex MPC and the RL
  // locomotion state issue this as pBody_des[2], so the two controllers hold
  // the same stance and the comparison is not confounded by posture.
  double body_height = 0.32;

  // SEPARABLE (see the parity spec): this is a legitimate tuning knob and may
  // differ between training and inference. It must nonetheless be EQUAL across
  // controllers in any run whose results are compared, and the value must be
  // reported alongside those results.
  //
  // Weight on relaxing the floating-base acceleration in the WBIC QP, against
  // W_rf = 1 on deviating from the commanded foot forces. High values make the
  // QP discard Fr_des to hold base acceleration -- at 1000 the RL policy's
  // vertical force command reached the robot with a gain of 0.02.
  double floating_base_weight = 50.0;

  Vec3<double> Kp_body = Vec3<double>(100.0, 100.0, 100.0);
  Vec3<double> Kd_body = Vec3<double>(10.0, 10.0, 10.0);

  Vec3<double> Kp_ori = Vec3<double>(100.0, 100.0, 100.0);
  Vec3<double> Kd_ori = Vec3<double>(10.0, 10.0, 10.0);

  Vec3<double> Kp_foot = Vec3<double>(500.0, 500.0, 500.0);
  Vec3<double> Kd_foot = Vec3<double>(10.0, 10.0, 10.0);

  Vec3<double> Kp_joint = Vec3<double>(3.0, 3.0, 3.0);
  Vec3<double> Kd_joint = Vec3<double>(1.0, 0.2, 0.2);
};

}  // namespace quadruped

#endif  // QUADRUPED_CONTROLPARAMS_HH
