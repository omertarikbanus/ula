"""An episode does not depend on where in the world it starts."""
from pathlib import Path

import envpool
import numpy as np
import pytest
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

CONFIG = (Path(__file__).resolve().parents[3]
          / "src/controller/config/robots/sim/envpool.toml")
# No noise and no pushes: the start position is the only difference.
OVERLAY = """
[simulation]
external_force_enable = false
sensor_noise_enable = false
initial_position = [{x}, {y}, 0.3]
[state_estimator]
state_source = "truth"
[logserver]
enabled = false
[rl_command_source]
policy_random_velocity_enabled = false
policy_base_velocity = [0.5, 0.0, 0.0]
"""


def joints(x=0.0, y=0.0, jitter=1e-6):
    """Joint angles of 8 robots in the first 0.3 s, which is more than one swing."""
    env = envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=8, seed=0,
                       sim_config_path=str(CONFIG),
                       sim_config_overlay=OVERLAY.format(x=x, y=y),
                       wbc_randomize_init=True, wbc_init_pos_jitter=jitter)
    env.reset()
    steps = [env.step(np.zeros((8, 25)))[0][:, 10:22] for _ in range(30)]
    env.close()
    return np.array(steps)


@pytest.mark.parametrize("start", [dict(x=3.0, y=-2.0), dict(jitter=1.0)])
def test_the_start_position_does_not_change_the_walk(start):
    np.testing.assert_allclose(joints(**start), joints(), atol=0.02)
