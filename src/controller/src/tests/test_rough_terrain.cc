// FillRoughTerrain on the training scene, measured with rays: the surface is
// where the data says (so columns run along x and rows along y), heights stay
// within +-h/2 in 1 cm steps, the square around the spawn point is level,
// every call draws a new ground, and height 0 is level everywhere.
// FillCourse on its scene: every kind appears, starts and ends level, and has
// the height the difficulty asks for; stairs rise vertically, and the robot
// touches every step it is lowered onto. GroundHeight agrees with the rays.
#include <mujoco/mujoco.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <map>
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

// Whether the robot, dropped to trunk height z at x, touches a box.
bool TouchesBox(const mjModel* m, mjData* d, double x, double z) {
  d->qpos[0] = x;
  d->qpos[1] = 0.4;
  d->qpos[2] = z;
  mj_forward(m, d);
  bool touches = false;
  for (int c = 0; c < d->ncon; ++c) {
    touches |= m->geom_type[d->contact[c].geom1] == mjGEOM_BOX ||
               m->geom_type[d->contact[c].geom2] == mjGEOM_BOX;
  }
  d->qpos[0] = -100.0;
  mj_forward(m, d);
  return touches;
}

void TestCourse() {
  char error[1000] = "";
  mjModel* m = mj_loadXML("src/controller/models/go2/scene_course.xml", nullptr,
                          error, sizeof(error));
  assert(m);
  mjData* d = mj_makeData(m);
  d->qpos[0] = -100.0;
  const int hfield = mj_name2id(m, mjOBJ_HFIELD, "terrain");
  const int geom = mj_name2id(m, mjOBJ_GEOM, "terrain");
  const double spawn_x = 0.01;
  std::mt19937 rng(7);
  // Highest point expected of each kind at difficulty 1.
  std::map<int, double> top = {
      {kRough, 0.16}, {kHill, 2.0 * std::tan(20.0 * M_PI / 180.0)},
      {kBlocks, 0.20}, {kStairs, 0.90}};
  std::map<int, int> seen;
  for (int draw = 0; draw < 20; ++draw) {
    const double level = draw % 2 ? 1.0 : 0.5;
    const auto course = quadruped::FillCourse(
        m, hfield, geom, {level, level, level, level}, spawn_x, rng);
    mj_forward(m, d);
    int hit = -1;
    double before = spawn_x;
    const std::vector<int> boxes = quadruped::CourseBoxes(m);
    for (const SimCourseObstacle& o : course) {
      for (double x = before; x < o.x0 - 0.06; x += 0.05) {
        assert(std::abs(RayHeight(m, d, x, 0.4, &hit)) < 1e-6);
      }
      double highest = 0.0;
      for (double x = o.x0; x < o.x1; x += 0.05) {
        for (double y = -2.5; y < 2.5; y += 0.1) {
          highest = std::max(highest, RayHeight(m, d, x, y, &hit));
          assert(hit == geom || m->geom_type[hit] == mjGEOM_BOX);
          // Between grid points MuJoCo splits a cell into two triangles, so
          // the faces of the rough tiles differ slightly.
          const double z = quadruped::GroundHeight(m, hfield, geom, boxes,
                                                   x + 1e-3, y + 1e-3);
          assert(std::abs(z - RayHeight(m, d, x, y, &hit)) <
                 (o.kind == kRough ? 0.03 : 1e-5));
        }
      }
      const double want = o.kind == kHill
                              ? 2.0 * std::tan(20.0 * M_PI / 180.0 * level)
                              : level * top[o.kind];
      assert(highest < want + 1e-6 && highest > 0.9 * want);
      if (o.kind == kStairs) {
        // The middle of every tread, up and down.
        for (int i = 0; i < 6; ++i) {
          const double z = level * 0.15 * (i + 1);
          assert(std::abs(RayHeight(m, d, o.x0 + 0.3 * i + 0.15, 0.4, &hit) - z) < 1e-6);
          assert(std::abs(RayHeight(m, d, o.x1 - 0.3 * i - 0.15, 0.4, &hit) - z) < 1e-6);
          // 2 mm in front of the step the ground is still that of the one below.
          assert(std::abs(RayHeight(m, d, o.x0 + 0.3 * i - 3e-3, 0.4, &hit) -
                          (z - level * 0.15)) < 1e-6);
          assert(TouchesBox(m, d, o.x0 + 0.3 * i + 0.15, z));
        }
        assert(!TouchesBox(m, d, o.x0 + 2.3, level * 0.9 + 0.6));
      }
      ++seen[o.kind];
      before = o.x1 + 0.06;
    }
    assert(course.size() >= 2);
  }
  assert(seen.size() == kNumCourseKinds);
  quadruped::FillCourse(m, hfield, geom, {}, spawn_x, rng);
  for (int i = 0; i < m->nhfielddata; ++i) assert(m->hfield_data[i] == 0.0f);
  for (int g : quadruped::CourseBoxes(m)) assert(m->geom_pos[3 * g + 2] < -5.0);
  mj_deleteData(d);
  mj_deleteModel(m);
}

}  // namespace

int main() {
  TestCourse();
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
