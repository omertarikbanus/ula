# Training experiments

One generic launcher is used for every run:

```bash
experiments/train.sh <run-name> [train.py args...]
# or
make train NAME=<run-name> ARGS="[train.py args]"
```

It runs `src/training/train.py` inside the `ula-dev` container and writes:

- `data/<run-name>/tb/` — TensorBoard logs
- `data/<run-name>/quadruped_ppo_model.zip` — policy
- `data/<run-name>/quadruped_ppo_model_vecnormalize.pkl` — normalization stats

`data/` is gitignored. `SIM_CONFIG` overrides the simulator TOML (default
`/app/src/controller/config/robots/sim/envpool_train_v1.toml`).

Example: stage 1 of the v1 "ours" recipe (20M steps at 1e-5 from scratch):

```bash
experiments/train.sh 261208_v1ours_s0 --purpose "v1 ours recipe, stage 1" \
  --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 1000000 --randomize-init \
  --total-timesteps 20000000 --learning-rate 1e-5 --force-new
```

The full recipe has three stages (see `experiments/archive/run_v1_ours_add.sh` at git tag `pass1`): this one,
then 10M steps and another 10M steps at 1e-6 with `--continue-training`. Each
stage runs under its own run name, seeded by copying the previous stage's
`quadruped_ppo_model.zip` and `quadruped_ppo_model_vecnormalize.pkl` into the new
`data/<run-name>/`; all stages use `--adaptive-lr 0 --target-kl 0.01
--checkpoint-freq 1000000 --randomize-init`.

## Runs: names and records

A run that trains a policy is named after the policy, `pi_<family>_<version>`
(e.g. `pi_00_0100`); [`POLICIES.md`](POLICIES.md) defines every family and
version. Other runs (smoke tests, speed tests) are named
`YYMMDD_<campaign>_[<variant>_]s<seed>`, e.g. `261208_epsrepro_s0`. `train.sh`
and the TRUBA job script refuse other names and a missing or empty
`--purpose "<why>"`. `--parent <run>` names the
earlier run to compare against (a directory, or a name next to this run's
directory).

At start `train.py` writes, next to the model, `RUN.md` (start time, host,
purpose, parent, the train.py arguments and code that differ from the parent,
commit, command, and at the end status, duration and steps), `source.diff` and
`source_untracked.txt` (the uncommitted work), and rebuilds `runs.md` in the
parent directory (`data/runs.md`) from the `RUN.md` of every run directory
there, at start and at end. Add evaluation notes under `## Result` in `RUN.md`.
SIGTERM and Ctrl-C end the run as `interrupted` (model saved); after SIGKILL the
record stays `running` (the TRUBA job script marks it `killed`).

## Parallel mode

The default. `train.py` learns from each rollout in a background thread while
the next one is collected, so the collecting policy is one update behind. Same
hyperparameters and saved files; checkpoints hold the collecting policy.
`--adaptive-lr` is refused (pass `--adaptive-lr 0`). `--no-parallel-mode` runs
the old sequential loop, e.g. to check a suspected parallel-mode problem.
One round (131,072 steps): laptop 60 s → 47 s,
TRUBA hamsi 27.8 s → 16 s. It trains like the sequential loop since the fix
in d7b4b31 (Epsilon s0 reproduction below). Record:
[`docs/PARALLEL_MODE.md`](../docs/PARALLEL_MODE.md).

## Epsilon reproduction (the paper's proposed controller)

Seed 0 of the paper recipe, reproduced on TRUBA (debug, orfoz, 56 cores, 2 h 15 min):

```bash
ssh truba "cd -P scratch/ula && sbatch -p debug -C orfoz -c 56 --time=4:00:00 \
  -J 261208_epsrepro_pfix_s0 ~/ula-train.slurm --purpose '<why>' \
  --sim-config-path /app/src/controller/config/robots/sim/envpool_train_ramp123.toml \
  --env-name QuadrupedWBC-v0 --seed 0 --num-envs 256 --randomize-init \
  --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 1000000 --std-max 0.30 \
  --std-min 0.05 --ent-coef 0.05 --learning-rate 1e-5 --total-timesteps 85000000 --force-new"
```

Push sweep, paper protocol (vectorised `--survival-only`, n=100, eval seed 100;
about 40 min per model on the laptop):

```bash
python3 evaluation/run.py sweep --controllers ours --disturbance velocity \
  --push-semantics add --force-frame body_latched_at_onset \
  --dirs fwd,back,left,right,up,down --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0 \
  --runs 100 --seed 100 --survival-only \
  --rl-model-ours /app/data/<run>/quadruped_ppo_model.zip --run-dir <YYMMDD>_full_<run>
```

Result: 76.98 against the recorded 77.43; Epsilon s0 itself scores 76.33 on
this build (`docs/memory/OPEN_ISSUES.md`, "Epsilon on the new stack").

The old per-run shell scripts are in [`archive/`](archive/); they target the
pass-1 toolchain and are kept as records only.
