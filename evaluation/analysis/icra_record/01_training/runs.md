# Training runs

Two policies are evaluated. They are **independent runs with different seeds
and different disturbance schedules**, not two checkpoints of one run. They
are referred to throughout as **gamma5@4M** (harness label `rl_X`) and
**gamma7** (label `rl_Y`).

Both use the same PPO configuration (`ppo_setup.md`), the same reward
(`reward.md`), the same 54/25 observation and action spaces
(`00_system/residual_formulation.md`), and the same base config
`envpool_train_Gamma5.toml`.

---

## gamma5 — three stages, fixed disturbance ceiling

Seed **0**. From scratch. Constant `external_force_max = [100, 100, 100]` N
(20 N·s/axis) throughout. KL-adaptive LR disabled.

| stage | directory | steps | learning rate | cumulative |
|---|---|---|---|---|
| 1 | `envpool/data/gamma5/` | 20,000,000 | 1e-5 | 20 M |
| 2 | `envpool/data/gamma5_stage2/` | 10,000,000 | 1e-6 | 30 M |
| 3 | `envpool/data/gamma5_stage3/` | 10,000,000 | 1e-6 | 40 M |

Checkpoints every 2 M steps.

**The evaluated policy is `gamma5_stage3/quadruped_ppo_model_ckpt_4000256.zip`
— 4 M steps into stage 3, i.e. approximately 34 M cumulative steps.** It is
*not* the final checkpoint. It was selected by a checkpoint sweep; the
selection and its bias are documented in
`03_results/checkpoint_trajectory/` and flagged in
`04_findings/limitations.md`.

**Provenance gap (recorded, not resolved).** Only stage 3 wrote a
`quadruped_ppo_model_manifest.json`. Stage 1 and stage 2 have no manifest, so
their exact launch arguments are not recoverable from disk. Their step counts
are inferred from checkpoint filenames and their learning rates from the
recipe stated in the header of `envpool_train_Gamma5.toml` ("stage 1: 20M
steps at a fixed 1e-5, stage 2: 10M steps at a fixed 1e-6"). Stage 3's
manifest is complete and confirms `continue_training: true`,
`learning_rate: 1e-6`, `seed: 0`, `num_envs: 256`, `target_kl: 0.01`,
`adaptive_lr: 0.0`, `std_max: 0.3`, `std_min: 0.05`,
`max_episode_steps: 1000`, started `2026-09-08T11:04:03`.

A separate 120 M-step run exists at `envpool/data/gamma5_scratch/`. **It is
not part of this lineage** and no result in this record uses it.

---

## gamma7 — twelve blocks, ramped disturbance ceiling

Seed **21**. From scratch. Driver: `evaluations/train_gamma7.py`; full
provenance including every launch command in
`results/20260908_gamma7_curriculum/state.json`.

Recipe: "gamma5 from scratch + ramped disturbance ceiling". The ramp is
applied **externally, block by block**, because the in-simulator curriculum
cannot be driven per-axis (see `environment.md`). Force ceiling starts at
40 N and ramps by 1.25× per block to a 160 N cap, reaching a plateau of
97.6 N (19.5 N·s/axis) at block 5.

| blocks | stage | force ceiling | N·s/axis | LR | steps each |
|---|---|---|---|---|---|
| 1–5 | explore | 40 → 97.6 N (×1.25/block) | 8.0 → 19.5 | 1e-5 | 2 M |
| 6–10 | explore | 97.6 N | 19.5 | 1e-5 | 2 M |
| 11–12 | settle | 97.6 N | 19.5 | 1e-6 | 5 M |

**Total 30 M steps.** The evaluated policy is
`results/20260908_gamma7_curriculum/final_model.zip` — the final checkpoint,
not a selected one.

Note that gamma7's plateau ceiling (19.5 N·s/axis) is marginally *below*
gamma5's constant 20 N·s/axis. The two runs therefore see almost the same
terminal disturbance distribution; gamma7 differs by reaching it gradually and
by seed.

---

## Artifacts

SHA-256, recorded so a downstream reader can verify they are evaluating the
same weights.

| file | sha256 | bytes |
|---|---|---|
| `envpool/data/gamma5_stage3/quadruped_ppo_model_ckpt_4000256.zip` | `eafca947e67d0b557155448b976f5ba72196ec516f8b406421a870181ed2f2d4` | 1364585 |
| `envpool/data/gamma5_stage3/quadruped_ppo_model_ckpt_4000256_vecnormalize.pkl` | `ba8c8b096fdcf47e5298c56621e103b2ecaa7ed3851bbc1e4d4a0d9dc025ef74` | 60683 |
| `results/20260908_gamma7_curriculum/final_model.zip` | `645ba42cad030ab7ca449c5e7640d0b5206fd7c727c27fb4167ae0aa0c8a0223` | 1364597 |
| `results/20260908_gamma7_curriculum/final_model_vecnormalize.pkl` | `3d8f7eacea7a7e878734c80e7a6d7fdf7e7caf85b89763de2bb49c2af9c24335` | 61091 |

Paths are host-relative to `/home/tarik/quadruped_ws/`. Inside the container
they appear under `/app/envpool/` and `/app/quadcontrol/`.

**Copies of all four files, plus the gamma5 manifest and the gamma7 curriculum
state, are held in [`../models/`](../models/README.md)** and are byte-identical
to the originals above. Neither original location is version-controlled, so the
copies in `models/` are what makes this record re-runnable from a clone.

**The `_vecnormalize.pkl` must be loaded with its checkpoint.** Observations
are normalised; evaluating a checkpoint against the wrong normaliser produces
silently wrong behaviour rather than an error.

---

## Seeds

| run | seed |
|---|---|
| gamma5 (all stages) | 0 |
| gamma7 | 21 |

**Two seeds is not a seed study.** Every between-policy difference in this
record is confounded with seed, and no claim distinguishing gamma5 from
gamma7 is supported. This is limitation L7 in `04_findings/limitations.md`.
