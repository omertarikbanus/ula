#pragma once

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <random>

namespace quadruped {

// Random rough ground for a MuJoCo height field, after mjlab's random_rough
// terrain (Apache-2.0): every grid point gets a height drawn uniformly from
// -height/2 to +height/2 in 1 cm steps, except the points within 0.5 m (per
// axis) of the spawn point, which stay level at z = 0.
//
// Writes the field's data in place. The geom must be axis-aligned: MuJoCo puts
// column c at x = pos_x + size_x * (2c / (ncol - 1) - 1), row r likewise in y,
// and the surface at pos_z + data * size_z. The caller checks that +-height/2
// fits inside that range.
inline void FillRoughTerrain(mjModel* m, int hfield, int geom, double height,
                             double spawn_x, double spawn_y, std::mt19937& rng) {
  constexpr double kStepM = 0.01;
  constexpr double kLevelHalfM = 0.5;
  const int nrow = m->hfield_nrow[hfield];
  const int ncol = m->hfield_ncol[hfield];
  const mjtNum* size = m->hfield_size + 4 * hfield;
  const mjtNum* pos = m->geom_pos + 3 * geom;
  float* data = m->hfield_data + m->hfield_adr[hfield];
  const int steps = std::max(1, static_cast<int>(std::lround(height / kStepM)));
  std::uniform_int_distribution<int> pick(0, steps);
  for (int r = 0; r < nrow; ++r) {
    const double y = pos[1] + size[1] * (2.0 * r / (nrow - 1) - 1.0);
    for (int c = 0; c < ncol; ++c) {
      const double x = pos[0] + size[0] * (2.0 * c / (ncol - 1) - 1.0);
      const bool level = !(height > 0.0) ||
                         (std::abs(x - spawn_x) <= kLevelHalfM &&
                          std::abs(y - spawn_y) <= kLevelHalfM);
      const double z =
          level ? 0.0 : height * (static_cast<double>(pick(rng)) / steps - 0.5);
      data[r * ncol + c] = static_cast<float>((z - pos[2]) / size[2]);
    }
  }
}

}  // namespace quadruped
