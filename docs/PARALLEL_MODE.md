# Parallel mode

Parallel mode is the default of `train.py` since 2026-12-07 (`--no-parallel-mode`
selects the old sequential loop). It learns from rollout k in a background
thread while rollout k+1 is collected. Code: `src/training/common/parallel_ppo.py`
(`learn_overlapped`), tests: `src/training/tests/test_parallel_ppo.py`.
"Parallel mode" is unrelated to EnvPool's async mode (see below).

## How it works

- Two PPO objects in one process: `model` collects and owns the env,
  callbacks, logger and saves; `learner`, an in-memory copy, runs `train()`.
- After each update `model` loads the learner's policy and optimizer state and
  the two rollout buffers swap. The collecting policy is exactly one update
  behind; the number of updates equals the number of rollouts.
- Runs repeat exactly (the collector uses torch's RNG, the learner numpy's),
  but are not seed-identical to `--no-parallel-mode` runs.
- The action-std clamp hooks the learner's optimizer. `--adaptive-lr` is
  refused (pass `--adaptive-lr 0` or `--no-parallel-mode`): it would steer the
  collecting copy, and its KL thresholds assume no lag. Torch stays at one thread.
- Checkpoints hold the collecting policy (one update behind a `--no-parallel-mode`
  checkpoint at the same step). Ctrl-C waits for the running update first.
- Before each update the learner recomputes the buffer's old log-probs and
  old values (the value-clip anchor) with its own current policy
  (`_train_on_learner_policy`); advantages and returns stay as computed at
  collection. Without this, ratio, clipping, `approx_kl` and `target_kl`
  were measured against the collecting policy, one update behind. The full
  85 M recipe (lr 1e-5, `target_kl` 0.01, 512 x 256 envs, run
  `261208_epsrepro_s0`) then learned worse than sequential: 36 updates
  skipped at step 0 ("max kl") vs 0, clip fraction 0.14–0.27 vs 0.07–0.14,
  `approx_kl` ~1.7x, action std at its cap at 40.5 M vs 28.3 M steps, final
  reward 652 vs 730. With the fix the first minibatch has ratio 1 and KL 0;
  the data is still one update older than the policy (no importance
  correction). On Pendulum (8 envs x 256, lr 3e-3, `target_kl` 0.01, 40
  rounds, 3 seeds): skipped updates 26 → 0 (sequential 0), mean clip
  fraction 0.12–0.13 → 0.06–0.07 (sequential 0.05–0.06).

## Measured (2026-12-06/07, 256 envs, 131,072 steps per round)

| Round time | `--no-parallel-mode` | Parallel |
|---|---|---|
| TRUBA hamsi, 28 cores (jobs 7150719, 7152317) | 27.8 s | 16 s |
| Laptop, Ryzen 4600H, 10 threads | 60 s | 47 s |

- TRUBA `--no-parallel-mode` round: 15.7 s simulation + 12.1 s learning on one core. With
  threads, learning slows to ~15 s, as long as the simulation, so speeding up
  only one of the two barely shortens the round.
- Threads vs two processes (job 7151977): 15.2 s vs 16.1 s per round. The 2x
  learning slowdown first seen on the laptop came from two threads sharing a
  core (SMT), not from Python's lock.
- 28 torch threads (job 7151511) made rounds slower: 34–43 s.

## EnvPool async mode (measured, not implemented)

Stepping the 256 envs in groups (`batch_size` < `num_envs`) with the policy
network and no SB3, one round:

| | Sync | Async, groups of 128 / 64 / 32 |
|---|---|---|
| TRUBA, 28 threads | 12.6 s (24.3 cores busy) | 11.1 / 11.1 / 11.2 s (27.7) |
| Laptop, 10 threads | 37.2 s | 36.6 / 36.8 / 37.2 s |

In parallel mode learning (~15 s) takes as long as the simulation, so async
stepping would save at most ~1 s per round on TRUBA. It also needs a custom rollout
loop (SB3 expects all envs every step). Not worth it now.

## Open

- The old-log-prob fix (see How it works), Epsilon s0 recipe, first 10 M steps
  on TRUBA orfoz (runs 261208_epsrepro_seq10m_s0, _pfix10m_s0): KL per update
  0.0034 / 0.0034 / 0.0057 and clip fraction 0.138 / 0.139 / 0.266 for
  Epsilon s0 / sequential / unfixed parallel; fixed parallel 0.0034 and
  0.138, action std at 10 M 0.094 (Epsilon 0.093, unfixed 0.075), no early
  stops, 10,800 steps/s (sequential 7,300). Full 85 M run
  (261208_epsrepro_pfix_s0, 2 h 15 min on orfoz 56): reward over the last
  10 M steps 735 (Epsilon s0-s2 730-735); push sweep 76.98 vs Epsilon s0's
  77.43 (paper protocol, n=100).
- Open issues: [`docs/memory/OPEN_ISSUES.md`](memory/OPEN_ISSUES.md).
