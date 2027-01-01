# Training on TRUBA

This page is for people with a TRUBA research-computing account. Set up VPN/SSH and
your own SSH alias `truba`; the commands assume your `~/scratch` link points to scratch.
Once the files are staged and the Slurm account in the script is set, submit a CPU job:

```bash
ssh truba "cd -P scratch/ula && sbatch -c 56 -J 261208_v1ours_s0 ~/ula-train.slurm \
  --target-kl 0.01 --checkpoint-freq 1000000 --randomize-init --purpose 'v1 ours recipe' \
  --total-timesteps 20000000 --learning-rate 1e-5 --force-new"
```

Expect a Slurm job ID, then a log under `~/scratch/ula/logs/` when it starts.
Set the core count for your queue and choose a fresh name for each new run.

ULA trains under Apptainer on CPU queues; you do not need a GPU. Flat-ground and
uneven-ground (bumps) training also run on one H100 (about 11 minutes on flat ground,
17 minutes on bumps, plus 1–2 minutes for scoring): see [On an H100](#on-an-h100).
The pinned `rtrobot` checkout must already be available locally. Keep the staged code, wheel
and image synchronized. Jobs resolve `~/ula` and the image symlink at startup; do not update
either while queued jobs still depend on them. Be aware that `rsync --delete` mirrors the
local checkout and removes extra files at the remote destination.

## Build and upload

From `~/ula` on the local machine, with `ula-dev` running. If `data/` is root-owned from the
container, restore its ownership with `sudo chown -R $USER: data`.

```bash
# Image: once per Dockerfile change (needs Apptainer: sudo apt install apptainer)
STAMP=$(date +%Y-%m-%d_%H%M)
mkdir -p data/images/archive
apptainer build data/images/archive/ula-dev-$STAMP.sif docker-daemon://ula:dev
ln -sfn archive/ula-dev-$STAMP.sif data/images/ula-dev-latest.sif
rsync -aP data/images/ truba:images/

# Wheel and code: before each batch of runs
make build
docker exec ula-dev bash -lc 'cd /app && cp -f $(bazel cquery --output=files //src/rl_env:wheel 2>/dev/null | grep whl) data/ula_envs.whl'
rsync -a data/ula_envs.whl truba:ula_envs.whl
rsync -a --delete --exclude /data/ --exclude '/bazel-*' ./ truba:ula/
```

Copy `experiments/ula-train.slurm` to `~/ula-train.slurm` on TRUBA
and replace `<account>` with your assigned account. Create the log directory once.
Submit from the resolved physical
scratch path (`cd -P`). The job unpacks the wheel in node-local `/tmp`, mounts the repo at
`/app`, and passes the allocated CPU count to EnvPool. The checked-in job template requests
28 cores; supply the queue's required count at submission (hamsi/orfoz production jobs have
required 56; check current site rules). Append `-c 56` after `sbatch` below where needed.
Treat the one-run, array and dependent examples as alternatives; they share example names.

```bash
scp experiments/ula-train.slurm truba:ula-train.slurm
ssh truba mkdir -p scratch/ula/logs
COMMON="--target-kl 0.01 --checkpoint-freq 1000000 --randomize-init"

# One run.
ssh truba "cd -P scratch/ula && sbatch -J 261208_v1ours_s0 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe' --total-timesteps 20000000 --learning-rate 1e-5 --force-new"

# Five seeds: the array appends _s0 ... _s4 and passes --seed.
ssh truba "cd -P scratch/ula && sbatch -J 261208_v1ours --array=0-4 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe, five seeds' --total-timesteps 20000000 --learning-rate 1e-5 --force-new"

# Recipe stages: FROM copies the model and normalization pair and sets --parent.
J=$(ssh truba "cd -P scratch/ula && sbatch --parsable -J 261208_v1ours_s0 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe, stage 1' --total-timesteps 20000000 --learning-rate 1e-5 --force-new")
ssh truba "cd -P scratch/ula && sbatch -J 261208_v1ours_stage2_s0 -d afterok:$J --export=ALL,FROM=261208_v1ours_s0 ~/ula-train.slurm $COMMON --purpose 'v1 ours recipe, stage 2' --continue-training --total-timesteps 10000000 --learning-rate 1e-6"
```

Epsilon example for the debug queue (confirm limits first; choose a fresh name when submitting):

```bash
ssh truba "cd -P scratch/ula && sbatch -p debug -C orfoz -c 56 --time=4:00:00 \
  -J 261208_epsrepro_pfix_s0 ~/ula-train.slurm --purpose '<why>' \
  --sim-config-path /app/src/controller/config/robots/sim/envpool_train_ramp123.toml \
  --env-name QuadrupedWBC-v0 --seed 0 --num-envs 256 --randomize-init \
  --target-kl 0.01 --checkpoint-freq 1000000 --std-max 0.30 \
  --std-min 0.05 --ent-coef 0.05 --learning-rate 1e-5 --total-timesteps 85000000 --force-new"
```

| Remote location | Contents |
|---|---|
| `~/ula/`, `~/ula_envs.whl` | Source with `.git` for provenance, and the built wheel |
| `~/images/ula-dev-latest.sif`, `~/images/archive/` | Current image link and retained image versions |
| `~/scratch/ula/<run>/`, `~/scratch/ula/runs.md` | Run output and the scratch run index |
| `~/scratch/ula/logs/` | Slurm stdout/stderr |
| `~/runs/<run>.tar.gz`, `~/runs/index.md` | Latest bundle for each name and one index row per attempt |

The script forwards TERM (two minutes before the time limit) and waits for the trainer to save
before packing `checkpoints.tar` and `tb.tar`. An interrupted Slurm job exits nonzero, so
`afterok` does not release its dependent. If the shell's exit trap runs and sees a stale
`running` record, it marks it `killed`; SIGKILL of the whole job can prevent the trap. The
scratch index may not reflect the trap update until the next trainer rebuilds it. The home
bundle retains provenance and the final model pair from successful or interrupted runs.

```bash
# Replace <run> with the actual name. Omit the exclude to get checkpoints.
rsync -a --exclude checkpoints.tar truba:scratch/ula/<run>/ data/<run>/
tar -xf data/<run>/tb.tar -C data/<run>
# After scratch is purged, recover the home bundle:
mkdir -p data/<run> && ssh truba cat runs/<run>.tar.gz | tar -xz -C data/<run>
```

Open the extracted `tb/` in TensorBoard. Scratch is subject to purge (the recorded retention
is 30 days); home keeps the bundle, not the full checkpoint history. At 256 envs on hamsi,
28 cores, measured rounds take ~16 s parallel vs 27.8 s sequential (20 M: ~41 vs 71 min).
Epsilon at 56 cores takes ~14.6 s/round on hamsi, ~11.8 s on orfoz (85 M: ~2.6 vs 2.1 h).
Budget roughly 1.5× the expected runtime; additional Torch threads slowed these runs.

## On an H100

`experiments/ula-train-h100.slurm` runs the [GPU trainer](training.md#on-the-gpu) for 85 M steps on one
H100 of `kolyoz-cuda` and scores the policy. This queue is on TRUBA's second cluster, ARF-ACC. It takes jobs
only from its login node `cuda-ui` (same VPN, same `/arf`) and has no debug queue. You need an account with
access to it. Below, `truba-acc` is an SSH alias for `cuda-ui`, set up like `truba`, and `<account>` that
account.

```bash
# Image: once per change of docker/gpu.Dockerfile
make gpu-image
mkdir -p data/images
apptainer build data/images/ula-gpu.sif docker-daemon://ula:gpu
rsync -aP data/images/ula-gpu.sif truba:images/

# Code and robot library: before each batch of runs, with no job waiting
make gpu-library gpu-bundle
rsync data/gpu/ula-gpu.tgz experiments/ula-train-h100.slurm truba:

# One run
ssh truba mkdir -p scratch/ula/logs
ssh truba-acc "cd -P scratch/ula && \
  sbatch -A <account> -J 261231_demo_s0 ~/ula-train-h100.slurm --purpose '<why>' --seed 0"
```

Options after the script's name replace its settings, for example `--obs-blocks est_foot,est_body
--contact-flags estimate`, or `--terrain-max-height 0.16 --n-steps 64 --std-max 0.50 --ent-coef 0.01`
for bumps (then also `--time=0:30:00` before the script's name; ~17 min train + 2 min score on one H100).

Before you submit, try the exact package on the local machine; it holds the library for the CPU too:

```bash
mkdir -p data/tmp/check && tar -xzf data/gpu/ula-gpu.tgz -C data/tmp/check
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e ULA_COMMIT=check \
  -v $PWD/data/tmp/check:/app -w /app ula:gpu python3 src/training/gpu/train.py \
  --purpose check --out /tmp/check_s0 --device cpu --env-name QuadrupedWBC-v3 \
  --num-envs 16 --n-steps 8 --batch-size 64 --total-timesteps 256 <the options of the run>
```

`/arf` counts files, so a job works in its own folder in `/tmp` on the node and
deletes it at the end; TRUBA does not. A run leaves two files: `ula/<run>.tar.gz` and its log. After the
[kick test](#kick-test), fetch both and delete them there, with the kick test's result and log:

```bash
rsync truba:scratch/ula/<run>.tar.gz truba:scratch/ula/logs/<run>-<job>.out data/ && tar -xzf data/<run>.tar.gz -C data
ssh truba 'rm scratch/ula/<run>.tar.gz scratch/ula/logs/<run>-<job>.out'
```

The log ends with the policy's score. A run on flat ground takes about 11 minutes (~145,000 steps/s)
and its score one or two more; on bumps (`--terrain-max-height 0.16 --n-steps 64 --std-max 0.50
--ent-coef 0.01`), 85 M steps take about 17 minutes (~89,000 steps/s) plus two minutes for scoring.
The script's settings are 4,096 robots, minibatches of 4,096 and a learning rate of 4e-5. In 12 M-step
tests they learned as well as minibatches of 1,024 at 1e-5. 16,384 robots ran twice as fast but had
learned nothing by then, after only 7 s of walking per robot. How well the policies do is in
[Policies](policies.md).

### Kick test

`experiments/ula-kicks.slurm` scores packed runs in the CPU simulator with `evaluation/run.py`, in the
CPU `debug` queue: 100 robots for each of the six directions at 3 and at 4 m/s, a minute per run.

```bash
make kicks-bundle      # builds the environments' wheel and packs it with the evaluation
rsync data/ula-kicks.tgz experiments/ula-kicks.slurm truba:scratch/ula/
ssh truba 'cd -P scratch/ula && sbatch -A $USER ula-kicks.slurm <run> [<run> ...]'
```

The log lists the survival per kick and the mean; `ula/ula-kicks-<job>.tgz` holds the summaries. With 100
robots a score is good to about ±10 points, and two training seeds can differ by 30 in one direction, so
compare means and more than one seed.

## Common errors

- **Submission denied:** submit from the resolved scratch path with `cd -P`, check the
  assigned account and choose the core count allowed by the queue.
- **Wheel or config missing:** sync the code and wheel together. Check the checkout
  location and the image link before submission.
- **Continuation blocked:** inspect the predecessor; `afterok` needs a successful exit
  even if an interrupted run saved a model.
