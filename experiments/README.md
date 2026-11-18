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

Example: the v1 "ours" recipe (20M steps at 1e-5 from scratch):

```bash
experiments/train.sh v1_ours \
  --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 2000000 \
  --total-timesteps 20000000 --learning-rate 1e-5 --force-new
```

The old per-run shell scripts are in [`archive/`](archive/); they target the
pass-1 toolchain and are kept as records only.
