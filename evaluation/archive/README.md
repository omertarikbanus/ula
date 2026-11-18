# Archived evaluation launchers

These are the shell campaign launchers from the old `quadcontrol/evaluations`
tree: the ladder/staged/height evaluation runners in this directory and the
`workstation/` channel-ablation runbook (its `preflight.sh` pins old EnvPool
hashes and the old workspace layout).

They ran on the **pass-1 toolchain**: Bazel 6.5 with the EnvPool `f411fc2`
patch overlay, image `envpool:may`, Python 3.10, MuJoCo 2.3.7 for the
environment (3.4.1 for the controller). They are kept as records of how the
campaigns were invoked and are **not runnable as-is** against the current
Bazel 9 / EnvPool 1.2.8 / MuJoCo 3.11 tree.

Current evaluation entrypoints are the Python tools in the parent directory
(see [`../README.md`](../README.md)). For exact reproduction of a pass-1
campaign, check out the `pass1` tag and read its `README.md` / `PLAN.md`.
