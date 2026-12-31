# Third-party code

ULA contains code by other people. This page lists it with its license.

| Part of ULA | Origin | License |
|---|---|---|
| `src/controller`: rigid-body dynamics, leg controller, gait and swing code, convex MPC, WBC and WBIC, math helpers, gamepad input, parts of the state estimator | [Cheetah-Software](https://github.com/mit-biomimetics/Cheetah-Software), MIT Biomimetic Robotics Lab | MIT, text below |
| `src/controller`: entry point, supervisor, MuJoCo driver, module setup, motor, IMU and clock interfaces (`MotorHW.hh`, `IMUHW.hh`, `SimMotorHW.*`, `SimIMUHW.*` and every file that says so), base of the default configs | Uluç Saranlı, RoboMETU | All rights reserved |
| `src/controller`: force estimator (`control/core/force_observer.hh`, `coriolis_t_v` in `control/core/dynamics.hh`), after Ozden et al., CASE 2024 | `demir-locomotion-sofware` | No public license |
| `src/controller/include/control/core/friction_qp.hh`: quadratic-program solver, fixed-size port of `QuadProg++.cc` | [QuadProg++](https://github.com/liuq/QuadProgpp), Luca Di Gaspero | MIT, text below |
| `src/controller/models/go2`: geometry, masses and meshes | `go2_description` in [unitree_ros](https://github.com/unitreerobotics/unitree_ros), Unitree Robotics | BSD 3-Clause, text below |
| `src/controller/src/hardware/mujocohw/RoughTerrain.hh`, `src/rl_env/gpu/ground.py`: random heights of the bumps, after `random_rough` | [mjlab](https://github.com/mujocolab/mjlab), The mjlab Developers | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), modified |
| `src/rl_env/quadruped_pd.h`: observation, reward, commands and pushes of the joint-position task, after `GO2RoughCfg` and `LeggedRobot` | [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym), Unitree Robotics, itself after legged_gym | BSD 3-Clause, text below |
| `src/rl_env/gpu/robot.hh`: random number generator splitmix64 | [splitmix64.c](https://prng.di.unimi.it/splitmix64.c), Sebastiano Vigna | Public domain |
| `src/rl_env`: structure of the environment classes, after `envpool/mujoco/gym/humanoid.h` | [EnvPool](https://github.com/sail-sg/envpool), Garena Online Private Limited | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), modified |

The libraries in `third-party/` keep their own license files: qpOASES (LGPL 2.1), and the
submodules EnvPool (Apache 2.0), rsl_rl, unitree_sdk2 and unitree_mujoco (BSD 3-Clause).
`rtrobot` (Uluç Saranlı, all rights reserved) is not distributed with ULA.

## Cheetah-Software

```
MIT License

Copyright (c) 2019 MIT Biomimetic Robotics Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## QuadProg++

```
MIT License

Copyright (c) 2007-2016 Luca Di Gaspero

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Unitree go2_description and unitree_rl_gym

```
BSD 3-Clause License

Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics") (go2_description)
Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics") (unitree_rl_gym)
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
