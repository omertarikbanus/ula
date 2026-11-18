# Archived experiment launchers

These shell scripts are the per-run training campaign launchers from the
pass-1 migration of the old `envpool` / `quadcontrol` workspace: the `run_v*`,
`run_gamma5`, `run_epsilon_seeds12`, `run_rudin*`, `run_height_*`, `run_ramp123`,
`run_add_pipeline` and `run_ablation_train` scripts, plus `reproduce_v9.sh` and
`apply_height_term.sh` (whose height-term change is already applied in
`src/rl_env`).

They ran on the **pass-1 toolchain**: Bazel 6.5 with the EnvPool `f411fc2`
patch overlay, image `envpool:may`, Python 3.10, MuJoCo 2.3.7 for the
environment (3.4.1 for the controller). They hash the installed EnvPool `.so`,
grep for `Successfully installed envpool`, and some commit/push results.

They are kept as a record of how each campaign was invoked. They are **not
runnable as-is** against the current Bazel 9 / EnvPool 1.2.8 / MuJoCo 3.11
tree. For current training use [`../train.sh`](../train.sh); for exact
reproduction of a pass-1 run, check out the `pass1` tag and read its
`README.md` / `PLAN.md`.
