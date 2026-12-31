"""The speed command: drawn from the run's seed, and used without the policy's residual."""
from pathlib import Path

import envpool
import numpy as np
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

CONFIG = (Path(__file__).resolve().parents[3]
          / "src/controller/config/robots/sim/envpool.toml")
# Heading 60 deg: forward speed in the body and world frames differ clearly.
OVERLAY = """
[simulation]
initial_yaw = 60.0
[rl_command_source]
policy_random_velocity_enabled = false
policy_base_velocity = [0.5, 0.0, 0.0]
"""


def test_speed_input_and_reward_ignore_the_velocity_residual():
    env = envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=4, seed=0,
                       sim_config_path=str(CONFIG), sim_config_overlay=OVERLAY,
                       wbc_init_speed_jitter=0.2)
    command = env.reset()[0][:, 0]
    assert len(np.unique(command)) == 4
    assert (np.abs(command - 0.5) <= 0.2).all()

    action = np.zeros((4, 25))
    for step in range(60):
        action[:, 0] = 1.0 if step % 20 < 10 else -1.0  # +-0.5 m/s
        obs, _, _, _, info = env.step(action)
        np.testing.assert_array_equal(obs[:, 0], command)
        np.testing.assert_allclose(info["reward_terms"][:, 0],
                                   np.exp(-3.0 * np.abs(obs[:, 1] - command)))
    env.close()


def commands(seed, overlay=""):
    """The speed commands of 4 robots in two episodes."""
    env = envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=4, seed=seed,
                       sim_config_path=str(CONFIG), sim_config_overlay=overlay)
    drawn = [env.reset()[0][:, 0] for _ in range(2)]
    env.close()
    return np.array(drawn)


def test_the_seed_draws_the_commands():
    np.testing.assert_array_equal(commands(5), commands(5))
    assert len(np.unique([commands(5), commands(6)])) == 16  # all of them differ
    pinned = "[rl_command_source]\npolicy_random_seed = 7\n"
    np.testing.assert_array_equal(commands(5, pinned), commands(6, pinned))
