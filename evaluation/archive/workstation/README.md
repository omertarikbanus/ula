# Workstation runbook — channel-ablation campaign

> **Historical.** This is the pre-monorepo workstation runbook. Its paths are
> relative to the old `~/quadruped_ws/quadcontrol/evaluations`; the live harness
> is described in [`../../README.md`](../../README.md). The scripts here
> (`campaign.sh`, `preflight.sh`) are kept as a record, not as current tooling.

Everything here is evaluation only. **No training is launched by any of it.**

## Quick start

```bash
cd ~/quadruped_ws/quadcontrol/evaluations

bash workstation/preflight.sh          # 1. verify host. Do not proceed unless PASS
DRY=1 bash workstation/campaign.sh all # 2. see every command, run nothing
bash workstation/campaign.sh calibrate # 3. measure throughput on THIS machine
bash workstation/campaign.sh grid0     # 4. seed 0   (~2.1 h at 0.7 s/episode)
bash workstation/campaign.sh grid1 grid2   # optional: the other two seeds
bash workstation/campaign.sh nominal   # optional: nominal cost, traced
bash workstation/campaign.sh analyse   # 5. v50 tables + journal metrics
```

Override any default inline: `RUNS=50 SEEDBASE=200 bash workstation/campaign.sh grid0`.

## What this collects and why

Seed 0's ablated arms already exist on the laptop, but they are **censored above
3.0 m/s** — 27 of 36 (direction, arm) pairs never reach 50% survival, so their
thresholds are bounds rather than measurements. The reference ladder reaches
5.0. These blocks recollect the reference *and* all five ablated arms on one
ladder (0.5-5.0) in one mode, which removes both problems at once.

| block | arms | episodes | wall clock |
|---|---|---|---|
| `grid0` / `grid1` / `grid2` | reference + 5 ablated | 10,800 per seed | ~2.1 h per seed |
| `nominal` | same 6, undisturbed, traced | 540 | ~1.8 h |

Grid: 6 directions x 10 rungs (0.5-5.0) x n=30, seeds 121-150, `add` semantics,
`body_latched_at_onset`, onset after 3 gait cycles.

## The two things that must not be got wrong

**1. Never mix vectorised and traced cells in one comparison.** `--survival-only`
runs all 30 episodes of a cell in one environment at 0.7 s/episode, against
10.6 s/episode for the traced serial path. But parity measured at three cells
showed the vectorised path survives **3-7 points lower every time**:

| cell | vectorised | traced |
|---|---|---|
| no_gait, up 3.0 | 0% | 3% |
| no_footsteps, left 2.5 | 50% | 57% |
| no_footsteps, left 3.0 | 20% | 27% |

Each difference is inside binomial noise at n=30, but all three run the same
direction. Mixing modes across arms biases every Delta-v50. `grid*` therefore
collects every arm in one mode; `nominal` is traced throughout because CoT and
torque need the timeseries.

**2. v50 must be reported with censoring.** A curve that never reaches 50%
inside the ladder has no v50. `expA_v50.py` reports it as `> ceiling` and
excludes it from the CSV's numeric column. Substituting the ceiling value would
understate strong arms and flatter weak ones — the exact error a saturated grid
invites (the laptop grid ran 95.2% survival overall).

## Analysis

```bash
# Survival thresholds with Wilson + bootstrap intervals and explicit censoring
python3 ../../expA_v50.py --ablated 'results/ws_grid_s0_*' --out analysis/s0_v50.csv

# Compare against a separately collected reference ladder
python3 ../../expA_v50.py --ablated 'results/ws_grid_s0_*' \
    --reference results/20260914_epsilon_s0_n100 --out analysis/s0_v50.csv

# Journal metrics (CoT, torque, power, tracking, recovery) -- traced runs only
python3 ../../run.py analyse --run <run-dir> --expected-runs 30

# Nominal cost per channel, joined across arms
python3 ../../ablation_analysis.py --prefix <nominal run prefix> --out analysis/nominal.csv
```

`journal_metrics.py` understands both disturbance protocols. Velocity cells
(`up_3mps`) populate `magnitude_mps`; legacy force cells (`fwd_8Ns`) populate
`impulse_Ns`. They are never written to the same column — `docs/controller/docs/ICRA_PAPER_REFERENCE.md`
forbids mixing m/s with N.s.

## Checkpoints

One per training seed, all at 85,016,320 transitions:

| seed | sha256 (first 16) |
|---|---|
| 0 | `82083cb577c8927f` |
| 1 | `6585dd8e30f26400` |
| 2 | `0aae65b1568677e3` |

`preflight.sh` verifies all three plus their `_vecnormalize.pkl` partners.

## Results so far

**Superseded twice over.** `docs/controller/docs/_archive/CHANNEL_MASKING_STUDY_SUPERSEDED.md`
(formerly `docs/controller/docs/ABLATION_RESULTS.md`) held seed-0 findings: foothold residual
carries lateral recovery (-39% / -28% v50 in left / right), gait rate is a
vertical contributor (-24% in up) and the costliest ablation at nominal (+32%
CoT), and three channels are recovery-silent. Those numbers came from censored
ablated arms; `grid0` (the 3-seed workstation campaign, itself archived at
`docs/controller/docs/_archive/CHANNEL_MASKING_STUDY_SUPERSEDED.md`) superseded them. That
entire eval-time-only methodology was in turn superseded 2026-09-16 by the
training-time ablation in `docs/controller/docs/ABLATION_RESULTS.md` — see that document for
the current result of record.

## Notes

- `run.py` holds `quadcontrol/data/current/.simulator.lock` for every
  simulator-using command; RL and WBIC cannot run concurrently (both bind
  LogServer UDP 5500). Blocks are serial by design.
- `evaluations/results/*` is gitignored. Raw episodes stay on the machine that
  produced them; commit the `analysis/` outputs and the docs instead.
- Result folders are timestamped, so re-running a block never overwrites an
  earlier collection.
