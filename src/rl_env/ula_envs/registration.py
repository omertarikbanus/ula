"""EnvPool task ids of the ULA quadruped environments."""

from envpool.registration import register

# The quadruped WBIC environment. All task ids are the same C++ env; they
# differ only in observation width (see quadruped_wbc.h).
#
#   v0   54 obs
#   v2   93 obs, estimator tail      -- the 54 inputs plus the disturbance
#                                       estimator's force and torque blocks
#                                       (selected by obs_blocks); runs the
#                                       estimator, which never changes control
#   v3  105 obs                      -- v2 plus est_leg, the per-leg force
#                                       estimate
for version in ("v0", "v2", "v3"):
    register(
        task_id=f"QuadrupedWBC-{version}",
        import_path="ula_envs",
        spec_cls="QuadrupedWBCEnvSpec",
        dm_cls="QuadrupedWBCDMEnvPool",
        gymnasium_cls="QuadrupedWBCGymnasiumEnvPool",
        post_constraint=True,
        max_episode_steps=1000,
        extended_observations=version != "v0",
        leg_observations=version == "v3",
    )

# End-to-end joint-position PD task: an exact recreation of unitree_rl_gym's
# Go2 recipe (see quadruped_pd.h). v1, not v0: v0 was an
# earlier partial port at 100 Hz whose dev checkpoints (data/rudin_*) must not
# load into these semantics.
#
#   frame_skip 10 control ticks x 2 ms = 0.02 s, the recipe's policy dt
#   (sim.dt 0.005 x decimation 4). The env refuses any other product.
#   max_episode_steps 1001: legged_gym times out when episode_length_buf >
#   max_episode_length (1000). The env reports timeouts in info["time_out"].
register(
    task_id="QuadrupedPD-v1",
    import_path="ula_envs",
    spec_cls="QuadrupedPDEnvSpec",
    dm_cls="QuadrupedPDDMEnvPool",
    gymnasium_cls="QuadrupedPDGymnasiumEnvPool",
    post_constraint=True,
    frame_skip=10,
    max_episode_steps=1001,
)
