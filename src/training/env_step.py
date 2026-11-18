# Copyright 2021 Garena Online Private Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import time
import envpool
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)


def gym_sync_step() -> None:
  num_envs = 1
  env = envpool.make_gymnasium(
      "QuadrupedWBC-v1",
      num_envs=num_envs,
      sim_config_path="/app/src/controller/config/robots/sim/envpool.toml",
  )
  
  print("\n\n\nCreated envpool env QuadrupedWBC-v1 with : ", num_envs, " environments\n\n\n")
  print(f"Observation space: {env.observation_space}")
  print(f"Observation shape: {env.observation_space.shape}")

  action= np.zeros((num_envs, env.action_space.shape[0]), dtype=np.float32)
  for env_id in range(num_envs):
    action[env_id][0]= 0.0
    # Contiguous force block layout in QuadrupedWBC-v1:
    # [3..14] -> per-leg [fx, fy, fz], so z-force indices are 5, 8, 11, 14.
    action[env_id][5]= 0.5
    action[env_id][8]= 0.5
    action[env_id][11]= 0.5
    action[env_id][14]= 0.5
    action[env_id][23]= 0.0   # body-height residual (0 -> commanded stance height)
    action[env_id][24]= 0.0   # gait phase delta

  # Ensure a clean initial episode state before stepping.
  try:
    env.reset()
    for _ in range(5000):
      obs, rew, term, trunc, info = env.step(action)
  except KeyboardInterrupt:
    print("Interrupted. Closing env to flush logs/video cleanly.")
    raise
  finally:
    env.close()
   



if __name__ == "__main__":
  t_begin = time.time()
  gym_sync_step()
  t_end = time.time()
  duration = t_end - t_begin
  print(f"Function {gym_sync_step.__name__} took {duration:.2f} seconds to run.")
  
