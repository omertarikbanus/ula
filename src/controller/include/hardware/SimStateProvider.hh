/*
 * Copyright (C) 2026 Ömer Tarık Banuş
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
