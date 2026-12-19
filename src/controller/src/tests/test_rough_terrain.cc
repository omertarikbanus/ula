// FillRoughTerrain on the training scene, measured with rays: the surface is
// where the data says (so columns run along x and rows along y), heights stay
// within +-h/2 in 1 cm steps, the square around the spawn point is level,
// every call draws a new ground, and height 0 is level everywhere.
#include <mujoco/mujoco.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "RoughTerrain.hh"

namespace {

// Height of the first surface below (x, y, 1 m), and the geom it belongs to.
// Cast 1 mm into the cell: in MuJoCo 3.11 a ray within about 1e-4 m of a grid
// point can miss the surface and stop on the field's base instead.
double RayHeight(const mjModel* m, mjData* d, double x, double y, int* geom) {
  const mjtNum from[3] = {x + 1e-3, y + 1e-3, 1.0};
  const mjtNum down[3] = {0.0, 0.0, -1.0};
  return 1.0 - mj_ray(m, d, from, down, nullptr, 1, -1, geom, nullptr);
}

}  // namespace

int main() {
  char error[1000] = "";
  mjModel* m = mj_loadXML("src/controller/models/go2/scene_rough.xml", nullptr,
                          error, sizeof(error));
  if (!m) {
    std::fprintf(stderr, "cannot load scene_rough.xml: %s\n", error);
    return 1;
  }
  mjData* d = mj_makeData(m);
  const int hfield = mj_name2id(m, mjOBJ_HFIELD, "terrain");
  const int geom = mj_name2id(m, mjOBJ_GEOM, "terrain");
  const int floor = mj_name2id(m, mjOBJ_GEOM, "floor");
  assert(hfield >= 0 && geom >= 0 && floor >= 0);
  const int nrow = m->hfield_nrow[hfield];
  const int ncol = m->hfield_ncol[hfield];
  const mjtNum* size = m->hfield_size + 4 * hfield;
  const mjtNum* pos = m->geom_pos + 3 * geom;
  const float* data = m->hfield_data + m->hfield_adr[hfield];
  // The floor lies under the field, so it fills no dip.
  assert(m->geom_pos[3 * floor + 2] <= pos[2] - size[3] + 1e-9);
  d->qpos[0] = -100.0;  // the robot out of the rays' way

  const double h = 0.12, spawn_x = 0.3, spawn_y = -0.2;
  std::mt19937 rng(7);
  quadruped::FillRoughTerrain(m, hfield, geom, h, spawn_x, spawn_y, rng);
  mj_forward(m, d);
  double lo = 1.0, hi = -1.0, sum = 0.0;
  int n = 0, rays = 0;
  for (int r = 0; r < nrow; ++r) {
    const double y = pos[1] + size[1] * (2.0 * r / (nrow - 1) - 1.0);
    for (int c = 0; c < ncol; ++c) {
      const double x = pos[0] + size[0] * (2.0 * c / (ncol - 1) - 1.0);
      const double z = pos[2] + data[r * ncol + c] * size[2];
      if (std::abs(x - spawn_x) <= 0.5 && std::abs(y - spawn_y) <= 0.5) {
        assert(std::abs(z) < 1e-6);
        continue;
      }
      assert(std::abs(z) <= h / 2 + 1e-6);
      assert(std::abs(z * 100.0 - std::round(z * 100.0)) < 1e-3);
      lo = std::min(lo, z);
      hi = std::max(hi, z);
      sum += z;
      ++n;
      if (r % 7 == 0 && c % 7 == 0) {
        // 1 mm from the grid point the surface is within 3 mm of it: no
        // slope between neighbours exceeds 1.2.
        int hit = -1;
        assert(std::abs(RayHeight(m, d, x, y, &hit) - z) < 3e-3);
        assert(hit == geom);
        ++rays;
      }
    }
  }
  assert(lo < -h / 2 + 1e-6 && hi > h / 2 - 1e-6);
  assert(std::abs(sum / n) < 0.002);
  assert(rays > 500);
  // Inside the square by more than a cell: its edge points may round either
  // way, and the rays land 1 mm into the next cell.
  for (double x = spawn_x - 0.35; x <= spawn_x + 0.35; x += 0.05) {
    for (double y = spawn_y - 0.35; y <= spawn_y + 0.35; y += 0.05) {
      int hit = -1;
      assert(std::abs(RayHeight(m, d, x, y, &hit)) < 1e-6);
    }
  }

  const std::vector<float> first(data, data + nrow * ncol);
  quadruped::FillRoughTerrain(m, hfield, geom, h, spawn_x, spawn_y, rng);
  int changed = 0;
  for (int i = 0; i < nrow * ncol; ++i) changed += data[i] != first[i];
  assert(changed > nrow * ncol / 2);

  quadruped::FillRoughTerrain(m, hfield, geom, 0.0, spawn_x, spawn_y, rng);
  for (int i = 0; i < nrow * ncol; ++i) {
    assert(std::abs(pos[2] + data[i] * size[2]) < 1e-6);
  }

  std::printf("rough terrain: %d heights in [%.3f, %.3f] m, mean %.4f m, %d rays\n",
              n, lo, hi, sum / n, rays);
  mj_deleteData(d);
  mj_deleteModel(m);
  return 0;
}
