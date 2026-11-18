// Python extension ula_envs._quadruped: the Quadruped* environments as
// EnvPool pools. The Python side (ula_envs/__init__.py) wraps them with
// envpool.python.api.py_env and registers the task ids.

#include "envpool/core/py_envpool.h"
#include "src/rl_env/quadruped_pd.h"
#include "src/rl_env/quadruped_wbc.h"

using QuadrupedWBCEnvSpec = PyEnvSpec<mujoco_gym::QuadrupedWBCEnvSpec>;
using QuadrupedWBCEnvPool = PyEnvPool<mujoco_gym::QuadrupedWBCEnvPool>;

using QuadrupedPDEnvSpec = PyEnvSpec<mujoco_gym::QuadrupedPDEnvSpec>;
using QuadrupedPDEnvPool = PyEnvPool<mujoco_gym::QuadrupedPDEnvPool>;

PYBIND11_MODULE(_quadruped, m) {
  REGISTER(m, QuadrupedWBCEnvSpec, QuadrupedWBCEnvPool)
  REGISTER(m, QuadrupedPDEnvSpec, QuadrupedPDEnvPool)
}
