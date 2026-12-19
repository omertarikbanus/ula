"""A sim config that cannot be loaded must raise, not hang the first reset."""
import envpool
import pytest
import ula_envs  # noqa: F401  (registers the Quadruped* task ids)


@pytest.mark.parametrize("task", ["QuadrupedWBC-v0", "QuadrupedPD-v1"])
def test_missing_sim_config_raises(task):
    with pytest.raises(RuntimeError, match="no_such.toml"):
        envpool.make(task, env_type="gymnasium", num_envs=2,
                     sim_config_path="/no_such_dir/no_such.toml")
