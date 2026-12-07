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
- `approx_kl`, `target_kl` and clipping compare against the collecting
  policy, one update behind, so KL reads higher (laptop, rounds 2–4:
  0.0029/0.0026/0.0022 vs 0.0025/0.0023/0.0022) and a binding `target_kl`
  stops updates sooner. No early stops at lr 1e-5; on Pendulum with
  `target_kl` 0.01 and lr 3e-3, 1,583 of 2,400 update steps ran vs 2,101.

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

- Training quality is not compared with `--no-parallel-mode` on purpose: exact
  reproduction of the ICRA runs is not required (2026-12-07), and parallel mode
  is the only mode used unless it is proven broken.
- Open issues: [`docs/memory/OPEN_ISSUES.md`](memory/OPEN_ISSUES.md).
