#pragma once

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "hardware/SimHW.hh"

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

// The obstacle course's blocks and steps: world boxes of the scene.
constexpr int kCourseBlocks = 144;
constexpr int kCourseSteps = 6;
constexpr int kCourseBoxes = kCourseBlocks + kCourseSteps;

inline std::vector<int> CourseBoxes(const mjModel* m) {
  std::vector<int> boxes;
  for (int g = 0; g < m->ngeom; ++g) {
    if (m->geom_bodyid[g] == 0 && m->geom_type[g] == mjGEOM_BOX) boxes.push_back(g);
  }
  return boxes;
}

// An obstacle course along +x: rough tiles, a hill, blocks and stairs, one
// after the other in random order, as many as fit the field, with 0.6 m of level
// ground before each. The kinds follow Rudin et al. (CoRL 2021). difficulty
// scales each kind from 0 (level) to 1:
//
//   rough   3 m    15 x 20 cm tiles, each up to 16 cm high
//   hill    5 m    20 degrees up over 2 m, 1 m top, down again
//   blocks  3 m    overlapping blocks of 0.25-0.6 m, up to 20 cm high
//   stairs  4.6 m  six 15 cm steps with 0.3 m treads, 1.6 m top, down again
//
// Rough tiles and the hill are drawn in the height field. Blocks and stairs are
// the scene's kCourseBoxes world boxes, moved into place, because a height field
// would slant their faces. Moving world geoms leaves MuJoCo's static bounding
// volumes stale, so the scene must disable the midphase.
//
// Same requirements on the geom as FillRoughTerrain; the ground starts at
// z = 0 and never goes below it. Returns the obstacles in order.
inline std::vector<SimCourseObstacle> FillCourse(
    mjModel* m, int hfield, int geom,
    const std::array<double, kNumCourseKinds>& difficulty, double spawn_x,
    std::mt19937& rng) {
  constexpr std::array<double, kNumCourseKinds> kLength = {3.0, 5.0, 3.0, 4.6};
  constexpr double kGap = 0.6;
  const int nrow = m->hfield_nrow[hfield];
  const int ncol = m->hfield_ncol[hfield];
  const mjtNum* size = m->hfield_size + 4 * hfield;
  const mjtNum* pos = m->geom_pos + 3 * geom;
  float* data = m->hfield_data + m->hfield_adr[hfield];
  const double cell_x = 2.0 * size[0] / (ncol - 1);
  const double cell_y = 2.0 * size[1] / (nrow - 1);
  const double left = pos[0] - size[0];
  auto uniform = [&rng](double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
  };
  std::fill(data, data + nrow * ncol,
            static_cast<float>(-pos[2] / size[2]));
  // Raises the grid points of a rectangle to height z, never lowering one.
  auto raise = [&](double x0, double x1, double y0, double y1, double z) {
    const float value = static_cast<float>((z - pos[2]) / size[2]);
    const int c0 = std::max(0, static_cast<int>(std::ceil((x0 - left) / cell_x - 1e-6)));
    const int c1 = std::min(ncol - 1, static_cast<int>(std::floor((x1 - left) / cell_x + 1e-6)));
    const int r0 = std::max(0, static_cast<int>(std::ceil((y0 - pos[1] + size[1]) / cell_y - 1e-6)));
    const int r1 = std::min(nrow - 1, static_cast<int>(std::floor((y1 - pos[1] + size[1]) / cell_y + 1e-6)));
    for (int r = r0; r <= r1; ++r) {
      for (int c = c0; c <= c1; ++c) {
        data[r * ncol + c] = std::max(data[r * ncol + c], value);
      }
    }
  };
  // Unused boxes wait far below the ground.
  std::vector<int> boxes = CourseBoxes(m);
  for (int g : boxes) m->geom_pos[3 * g + 2] = -10.0;
  auto place = [&](double x0, double x1, double y0, double y1, double z) {
    if (z < 1e-3) return;
    const int g = boxes.back();
    boxes.pop_back();
    const mjtNum half[3] = {(x1 - x0) / 2, (y1 - y0) / 2, 0.5};
    const mjtNum center[3] = {(x0 + x1) / 2, (y0 + y1) / 2, z - half[2]};
    std::copy_n(center, 3, m->geom_pos + 3 * g);
    std::copy_n(half, 3, m->geom_size + 3 * g);
    std::copy_n(half, 3, m->geom_aabb + 6 * g + 3);
    m->geom_rbound[g] = std::hypot(half[0], half[1], half[2]);
  };

  const double y0 = pos[1] - size[1], y1 = pos[1] + size[1];
  std::vector<SimCourseObstacle> course;
  std::array<int, kNumCourseKinds> order = {kRough, kHill, kBlocks, kStairs};
  std::shuffle(order.begin(), order.end(), rng);
  double x = spawn_x + kGap;
  for (int kind : order) {
    const double d = std::clamp(difficulty[kind], 0.0, 1.0);
    const double end = x + kLength[kind];
    if (end > left + 2.0 * size[0]) break;
    if (kind == kRough) {
      // A tile is level up to one cell short of the next, so none overlap.
      for (double tx = x; tx + 0.15 <= end + 1e-6; tx += 0.15) {
        for (double ty = y0; ty <= y1; ty += 0.20) {
          raise(tx, tx + 0.15 - cell_x, ty, ty + 0.20 - cell_y,
                d * uniform(0.0, 0.16));
        }
      }
    } else if (kind == kHill) {
      const double rise = std::tan(20.0 * M_PI / 180.0 * d);
      for (int c = 0; c < ncol; ++c) {
        const double cx = left + c * cell_x;
        const double run = std::min({cx - x, end - cx, 2.0});
        if (run > 0.0) raise(cx, cx, y0, y1, run * rise);
      }
    } else if (kind == kBlocks) {
      for (int b = 0; b < kCourseBlocks; ++b) {
        const double bx = uniform(x, end - 0.6), by = uniform(y0, y1);
        place(bx, bx + uniform(0.25, 0.6), by, by + uniform(0.25, 0.5),
              d * uniform(0.05, 0.20));
      }
    } else {
      for (int step = 0; step < kCourseSteps; ++step) {
        place(x + 0.3 * step, end - 0.3 * step, y0, y1, d * 0.15 * (step + 1));
      }
    }
    course.push_back({kind, x, end});
    x = end + kGap;
  }
  return course;
}

// Height of the ground at (x, y): the height field (z = 0 without one) or the
// top of the highest world box there, whichever is higher. Boxes must be
// upright and unrotated, as the course's are.
inline double GroundHeight(const mjModel* m, int hfield, int geom,
                           const std::vector<int>& boxes, double x, double y) {
  double z = 0.0;
  if (hfield >= 0) {
    const int nrow = m->hfield_nrow[hfield];
    const int ncol = m->hfield_ncol[hfield];
    const mjtNum* size = m->hfield_size + 4 * hfield;
    const mjtNum* pos = m->geom_pos + 3 * geom;
    const float* data = m->hfield_data + m->hfield_adr[hfield];
    const double col = std::clamp((x - pos[0] + size[0]) / (2.0 * size[0]) * (ncol - 1),
                                  0.0, ncol - 1.0);
    const double row = std::clamp((y - pos[1] + size[1]) / (2.0 * size[1]) * (nrow - 1),
                                  0.0, nrow - 1.0);
    const int c = std::min(static_cast<int>(col), ncol - 2);
    const int r = std::min(static_cast<int>(row), nrow - 2);
    const double u = col - c, v = row - r;
    const float* at = data + r * ncol + c;
    z = pos[2] + size[2] * ((1 - v) * ((1 - u) * at[0] + u * at[1]) +
                            v * ((1 - u) * at[ncol] + u * at[ncol + 1]));
  }
  for (int g : boxes) {
    const mjtNum* center = m->geom_pos + 3 * g;
    const mjtNum* half = m->geom_size + 3 * g;
    if (std::abs(x - center[0]) <= half[0] && std::abs(y - center[1]) <= half[1]) {
      z = std::max(z, static_cast<double>(center[2] + half[2]));
    }
  }
  return z;
}

}  // namespace quadruped
