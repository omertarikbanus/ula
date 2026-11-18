"""ULA quadruped environments for EnvPool.

Importing this package registers the task ids with EnvPool:

    import envpool
    import ula_envs  # noqa: F401
    env = envpool.make("QuadrupedWBC-v1", env_type="gymnasium", num_envs=4)
"""

from envpool.python.api import py_env

from ula_envs._quadruped import (
    _QuadrupedPDEnvPool,
    _QuadrupedPDEnvSpec,
    _QuadrupedWBCEnvPool,
    _QuadrupedWBCEnvSpec,
)

(
    QuadrupedWBCEnvSpec,
    QuadrupedWBCDMEnvPool,
    QuadrupedWBCGymnasiumEnvPool,
) = py_env(_QuadrupedWBCEnvSpec, _QuadrupedWBCEnvPool)

(
    QuadrupedPDEnvSpec,
    QuadrupedPDDMEnvPool,
    QuadrupedPDGymnasiumEnvPool,
) = py_env(_QuadrupedPDEnvSpec, _QuadrupedPDEnvPool)

from ula_envs import registration  # noqa: E402,F401  (needs the classes above)

__all__ = [
    "QuadrupedWBCEnvSpec",
    "QuadrupedWBCDMEnvPool",
    "QuadrupedWBCGymnasiumEnvPool",
    "QuadrupedPDEnvSpec",
    "QuadrupedPDDMEnvPool",
    "QuadrupedPDGymnasiumEnvPool",
]
