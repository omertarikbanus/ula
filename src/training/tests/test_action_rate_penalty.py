"""The action-smoothness term is minus the summed squared action change."""
from pathlib import Path

import envpool
import numpy as np
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

CONFIG = (Path(__file__).resolve().parents[3]
          / "src/controller/config/robots/sim/envpool.toml")
ACTION_SMOOTH = 6  # index in info["reward_terms"]


def test_action_smooth_term_is_linear_in_the_squared_change():
    env = envpool.make("QuadrupedWBC-v0", env_type="gymnasium", num_envs=2, seed=0,
                       sim_config_path=str(CONFIG))
    env.reset()
    rng = np.random.default_rng(0)
    prev = None
    for _ in range(4):
        action = rng.uniform(-0.5, 0.5, (2, 25))
        terms = env.step(action)[-1]["reward_terms"]
        assert terms.shape == (2, 9)
        expected = 0.0 if prev is None else -((action - prev) ** 2).sum(axis=1)
        np.testing.assert_allclose(terms[:, ACTION_SMOOTH], expected, rtol=1e-6)
        prev = action
    env.close()
