/*
 * Copyright (C) 2005-2025 Uluç Saranlı. All Rights Reserved
 *
 * This file is part of the RoboMETU robot control software library
 * collection. Unauthorized copying of this file, via any medium is
 * strictly prohibited.
 */

#ifndef QUADRUPED_SIM_STATE_PROVIDER_HH
#define QUADRUPED_SIM_STATE_PROVIDER_HH

struct SimBaseState {
  double time = 0.0;
  double position[3] = {0.0, 0.0, 0.0};
  double orientation[4] = {1.0, 0.0, 0.0, 0.0};  // w, x, y, z
  double v_world[3] = {0.0, 0.0, 0.0};
  double omega_body[3] = {0.0, 0.0, 0.0};
};

class SimStateProvider {
 public:
  virtual ~SimStateProvider() = default;
  virtual bool getSimBaseState(SimBaseState& out) const = 0;
};

#endif  // QUADRUPED_SIM_STATE_PROVIDER_HH
