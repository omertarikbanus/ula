// A control tick of 2 ms is two physics steps of 1 ms. Their sum can miss the
// end of the tick by a rounding error, which must not cost a third step.
#include <mujoco/mujoco.h>

#include <cassert>
#include <cstdio>

#include "supervisor/RLPipelineRuntime.hh"

namespace {

constexpr char kOverlay[] = R"(
[simulation]
model_path = "src/controller/models/go2/scene.xml"
urdf_path = "src/controller/models/go2/go2.urdf"
[logserver]
enabled = false
)";

int steps = 0;
void CountStep(const mjModel*, mjData*) { ++steps; }

}  // namespace

int main() {
  quadruped::RLPipelineRuntime::Options options;
  options.sim_config_path = "src/controller/config/robots/sim/envpool.toml";
  options.sim_config_overlay = kOverlay;
  quadruped::RLPipelineRuntime runtime(options);
  assert(runtime.initialize());

  mjcb_passive = CountStep;  // MuJoCo calls it once in every step
  int other = 0;
  constexpr int kTicks = 2000;
  for (int tick = 0; tick < kTicks; ++tick) {
    steps = 0;
    runtime.stepFrame();
    other += steps != 2;
  }
  mjcb_passive = nullptr;
  std::fprintf(stderr, "ticks without exactly two physics steps: %d of %d\n", other,
               kTicks);
  assert(other == 0);
}
