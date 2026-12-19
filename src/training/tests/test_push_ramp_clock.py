"""The push ramp advances with simulated time, whatever the physics step."""
from pathlib import Path

import envpool
import numpy as np
import pytest
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)

CONFIG = (Path(__file__).resolve().parents[3]
          / "src/controller/config/robots/sim/envpool_train_ramp123.toml")
CONTROL_TICKS_PER_STEP = 5
CONTROL_TICKS_PER_RESET = 6


def _make(overlay, **kwargs):
    return envpool.make(
        "QuadrupedWBC-v0", env_type="gymnasium", num_envs=2, seed=0,
        sim_config_path=str(CONFIG), **kwargs,
        sim_config_overlay="[simulation]\nexternal_force_ramp_fractions = [0.25, 0.75]\n"
                           + overlay)


@pytest.mark.parametrize("control_dt", [0.001, 0.002])
def test_ramp_follows_simulated_time_across_resets(control_dt):
    env = _make("external_force_ramp_total_time = 4.0\n"
                f"[control_parameters]\ncontroller_dt = {control_dt}\n",
                max_episode_steps=60)
    env.reset()
    action = np.zeros((2, 25))
    times, levels = [], []
    for _ in range(round(4.4 / (CONTROL_TICKS_PER_STEP * control_dt))):
        info = env.step(action)[-1]
        times.append(info["force_ramp_time"])
        levels.append(info["force_ramp_level"])
    env.close()
    times, levels = np.array(times), np.array(levels)

    # The step that resets an episode runs the ticks that settle the new one.
    ticks = np.diff(times, axis=0) / control_dt
    np.testing.assert_allclose(ticks, np.round(ticks), atol=1e-6)
    assert set(np.unique(np.round(ticks))) == {CONTROL_TICKS_PER_STEP,
                                               CONTROL_TICKS_PER_RESET}
    np.testing.assert_array_equal(levels, (times >= 1.0).astype(int) + (times >= 3.0))
    assert levels[-1].tolist() == [2, 2]


def test_removed_step_count_key_raises():
    with pytest.raises(RuntimeError, match="external_force_ramp_total_time"):
        _make("external_force_ramp_total_time = 4.0\n"
              "external_force_ramp_total_steps = 332031\n")
