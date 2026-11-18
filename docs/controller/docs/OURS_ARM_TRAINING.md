> Commands in this document use the pre-monorepo layout (envpool/quadcontrol repos); see the root README.md for the current workflow.

# Proposed-controller development record

This file preserves the training and evaluation history that led to the current
hierarchical residual-learning recipe. It is a provenance reference, not the
paper-facing method definition. Start with `docs/controller/docs/ICRA_PAPER_REFERENCE.md`.

The current paper recipe is internally named Epsilon: one 85M-step run from
scratch for each of seeds 0, 1, and 2, with a monotone in-environment cardinal
ceiling schedule. All three seeds are trained and evaluated; the result of
record is `docs/controller/docs/EPSILON_PROPOSED_MODEL.md`. `v9_explore` remains the leading
evaluated predecessor but no longer supplies provisional numbers.
Gamma, Delta, v1, v4--v10, and Epsilon are run names, not separate paper
methods.

Written 2026-09-14 and updated after the current recipe was selected.
Historical measurements below are read from the artifacts, not from
memory: checkpoint SHA-256, the config include chains, the saved PPO
hyperparameters, and the archived evaluation cells.

---

## 0. Current recipe

`experiments/archive/run_ramp123.sh` replaces the v4--v9 five-stage search chain. It trains
85M environment interactions per seed with fixed learning rate `1e-5`, fixed
`ent_coef = 0.05`, and the standard-deviation clamp `[0.05, 0.30]`. The six
cardinal velocity-change ceilings are 1.0 m/s through 8.1M steps, 2.0 m/s
through 24.3M, and 3.0 m/s for the remainder. Checkpoints are retained because
the best policy may precede the final 85M checkpoint.

The longer horizon follows the observation that development runs continued to
learn until roughly 70M interactions. The one-run schedule removes repeated
environment construction, hand-offs, and coupled hyperparameter changes from
the paper recipe. The matched-envelope and entropy variants are optional
diagnostics, not required paper ablations.

## 1. Leading evaluated predecessor: `v9_explore`

| | |
|---|---|
| path | `envpool/data/v9_explore/` |
| model sha256 | `7ee2c4c3039470c5dd8913e989fee020eb38925d90b1e280744a5b2a0e5b365a` |
| vecnormalize sha256 | `1e94072fc2e3c69d4fd072b03e3de6819697d05a691a68ee73bd8b814c88b412` |
| cumulative steps | 55.2 M |
| this stage | 9.04 M @ lr 1e-5, **`ent_coef 0.05`** |
| training config | `envpool_train_v3_card_f.toml` (ceilings 3.0 m/s ×6) |
| ladder, 60-cell grid | **59.94 %** |
| ladder, 42-cell grid | **79.92 %** |
| launcher | `experiments/archive/run_v9_explore.sh` |
| archived ladder | `evaluations/results/20260914_v9_explore_n30/` |

The v8-to-v9 boundary changed **both** learning rate (`1e-6` to `1e-5`) and
entropy coefficient (0.01 to 0.05). The improvement is real within this
development measurement, but its cause is not isolated. Do not state that the
entropy increase alone made v9 work.

```
              60-cell    42-cell     vs v8 (42-cell)
v9             59.94      79.92       +4.37 pts   z = 2.64
v8             57.06      75.56
v5_c1          56.67      74.60
v1 (n=100)     54.93      72.40
kim (n=100)       —       66.57       v9 vs kim +13.35, z = 9.94
```

This was the only development-stage boundary whose improvement cleared the
±2.3-point interval, and it was not concentrated in one direction: `fwd`
+9.6, `left` +8.6, `right` +7.1 over v8, all moving together.

Why increased exploration became a hypothesis: action std was **not** collapsed going in.
It stood at 0.0916 against a 0.30 clamp — 3.3× headroom it was not using — and
`action_saturation_fraction` was 0.000, so the policy was not pinned at its
action limits either. The later entropy ablation can test whether exploration
was the binding constraint; the v9 transition itself cannot establish that.

Over the run std rose **0.0916 → 0.1648** (+80 %), still climbing linearly at
+0.0092 per M steps when the 9 M ended — so exploration had not equilibrated
and the run stopped before the effect was exhausted. `clip_fraction` 0.126 and
`approx_kl` 0.0033 (against `target_kl` 0.01) confirm the weights were moving
throughout, unlike v8's near-no-op. Training ended at reward 494.5, fall 0.458 —
the fall rate *improved* over the run despite the noisier policy.

### Recreating v9 exactly

Everything needed is in git. From the committed parent:

```bash
cd envpool
bash run_v9_explore.sh          # seeds from data/v8_lr1e6, trains, then ladders
```

That script is the record: it copies both the model zip and the VecNormalize
pickle from `data/v8_lr1e6/`, then runs

```bash
python3 examples/train.py \
  --sim-config-path /app/quadcontrol/config/robots/sim/envpool_train_v3_card_f.toml \
  --adaptive-lr 0 --target-kl 0.01 --checkpoint-freq 1000000 --randomize-init \
  --ent-coef 0.05 --std-max 0.30 \
  --tb-log-dir ./data/v9_explore/tb \
  --model-save-path ./data/v9_explore/quadruped_ppo_model \
  --total-timesteps 9000000 --learning-rate 1e-5 --continue-training
```

### From a cold start

```bash
cd envpool
bash reproduce_v9.sh            # build, 5 stages, 55.3 M steps, then the ladder
```

**Do not chain the original launchers for this.** They cannot reproduce v9 on a
clean machine: `run_v4_cardinal.sh` opens by waiting for a v3 ladder and
`pkill`-ing its driver, which blocks forever when no v3 run exists; and
`run_v5_continue.sh` is an eight-cycle adaptive loop whose stopping rule reads
measured ladder scores, so it does not halt at the single cycle that produced
`v5_c1`. `reproduce_v9.sh` is those five stages with the session-specific
scaffolding removed and nothing adaptive left in it.

| stage | steps | lr | config | ceilings m/s | `ent_coef` | equals |
|---|---|---|---|---|---|---|
| 1 | 8 M | 1e-5 | `card_a` | 2.0 2.5 1.25 1.5 1.6 2.75 | 0.01 | `v4_card_a` |
| 2 | 14 M | 1e-5 | `card_b` | 4.0 5.0 2.5 3.0 3.2 5.5 | 0.01 | `v4_card_b` |
| 3 | 14 M | 1e-5 | `card_c` | 2.0 ×6 | 0.01 | `v5_c1` |
| 4 | 10 M | 1e-6 | `card_f` | 3.0 ×6 | 0.01 | `v8_lr1e6` |
| 5 | 9 M | 1e-5 | `card_f` | 3.0 ×6 | **0.05** | **`v9_explore`** |

Stage 5 differs from stage 4 only in the learning rate returning to 1e-5 and
the entropy coefficient rising from 0.01 to 0.05. Stages 1–4 leave `ent_coef`
at `create_ppo_model`'s default (`examples/common/utils.py:89`); only stage 5
passes `--ent-coef`.

Every stage runs `--seed 0 --num-envs 256 --randomize-init --adaptive-lr 0
--target-kl 0.01 --std-max 0.30 --std-min 0.05`. All five configs are committed
in `quadcontrol/config/robots/sim/`.

**Determinism.** Same seed, but PPO over 256 asynchronous environments is not
bit-reproducible — thread interleaving changes batch order. Expect the ladder
to land within the ±2.3-point interval of 59.94, not exactly on it. If it comes
back below ~57 something structural differs; check the simulator sha first.

**The simulator binary matters.** All of v4–v10 share
`mujoco_gym_envpool.so` sha256 `a1238a65562aef1f391ab8af34fbeebf8d4c56abae947
5ca293d7c73e3f2f6be`, built with `kPRelMax = 0.30` in `MdlFootstepPlanner.cc`
(commit `dfdd18d`). Rebuild from a tree where that constant differs and the
numbers here will not reproduce.

---

## 2. Its predecessors

| | `v5_c1` | `v8_lr1e6` |
|---|---|---|
| path | `envpool/data/v5_c1/` | `envpool/data/v8_lr1e6/` |
| model sha256 | `d7cc97c8ad4a48a5545899129a983d1eaee46b0734f7a32de1305cd23439ab50` | `0754e32c52e4741a827b6b7dafb23971b6f33a3e09b287edfcdacee8b6021d53` |
| vecnormalize sha256 | `9658361849164ba36690fd1a412dc484affba2289f684091b2b194a39ac1c0ec` | `0dd64e0fe4f3979bd601163f45835a3f01b3a9c4e89367729da9d9ec5467d3da` |
| cumulative steps | 36.2 M | 46.2 M |
| training config | `envpool_train_v3_card_c.toml` | `envpool_train_v3_card_f.toml` |
| disturbance ceilings | 2.0 m/s, all six | 3.0 m/s, all six |
| learning rate (final stage) | 1e-5 | 1e-6 |
| ladder, 60-cell grid | 56.67 % | 57.06 % |
| ladder, 42-cell grid | 74.60 % | 75.56 % |

Both share the same simulator binary, `mujoco_gym_envpool.so` sha256
`a1238a65562aef1f391ab8af34fbeebf8d4c56abae9475ca293d7c73e3f2f6be`, built
2026-09-14 00:22 with `kPRelMax = 0.30` in `MdlFootstepPlanner.cc`.

**The two are not separable by the evaluation.** 57.06 − 56.67 = 0.39 points
against a ±2.3-point 95 % interval, and their per-direction 50 % cliffs agree
to 0.04–0.15 m/s on a grid whose resolution is 0.5 m/s. Choose between them on
grounds other than the ladder — see §8.

---

## 3. Historical lineage

Both descend from one cold start. No stage reused a directory, because
`model.learn()` defaults to `reset_num_timesteps=True` and a shared directory
would have later stages overwrite earlier checkpoints at identical step
numbers.

```
(scratch)
  └─ v4_card_a    8.1 M @ 1e-5   card_a  ceilings 2.0/2.5/1.25/1.5/1.6/2.75
       sha 27879dfe4af81019ced7bc7c15b1f9e20d8c2c3f8ab7a4e8f8fbc4344c4f7380
       └─ v4_card_b   14.0 M @ 1e-5   card_b  ceilings 4.0/5.0/2.5/3.0/3.2/5.5
            sha d366849a20cb85520331aed3a40eede4a33b18d252657a5bcc924fbfe3a64e19
            └─ v5_c1      14.0 M @ 1e-5   card_c  ceilings 2.0 ×6
                 └─ v8_lr1e6  10.1 M @ 1e-6   card_f  ceilings 3.0 ×6
                      └─ v9_explore  9.0 M @ 1e-5  card_f, ent_coef 0.05  ← LEADING
                           sha 7ee2c4c3039470c5dd8913e989fee020eb38925d90b1e280744a5b2a0e5b365a
                           └─ v10_v9ext  up to 40 M @ 1e-5, identical params
                                              (diagnostic extension)
```

Launchers, in `envpool/`: `run_v4_cardinal.sh`, `run_v5_continue.sh`,
`run_v8_lr1e6.sh`, `run_v9_explore.sh`, `run_v10_v9ext.sh`. Each seeds the next stage by copying both the model zip and
the VecNormalize pickle, then runs with `--continue-training`.

The `v1` lineage (`data/v1_ours_add_stage{1,2,3}`, 40 M steps, box sampler) is a
**separate** cold start, not an ancestor of these. It is the reference point in
§7 and was trained with `kPRelMax = 0.15`.

---

## 4. Environment and task

| | |
|---|---|
| env | `QuadrupedWBC-v1` (envpool), 256 parallel environments |
| control rate | 100 Hz |
| episode | 1000 steps = 10 s |
| observation | 54-dim |
| action | 25-dim — GRF residuals, footstep xy residuals, height residual |
| robot | Unitree Go2, `go2/base_link_inertia` |
| push semantics | `add` — the kick superposes on base velocity |
| initial-state randomisation | `--randomize-init`: base x/y ±0.010 m, roll/pitch ±0.010 rad, yaw ±0.020 rad, each joint ±1°; plus `initial_height_noise = 0.03` on spawn z |

Commanded velocity is resampled per episode: `vx ~ U(0, 1.0)`, `vy ~ U(−0.2, 0.2)`,
`yaw ~ U(−0.2, 0.2)` m/s around a 0.8 m/s base — inherited from Gamma5 and
unchanged throughout.

### Config include chain

```
envpool_train_v3_card_{c,f}.toml      disturbance ceilings, cardinal sampler
  └─ envpool_train_v1.toml            velocity-type pushes, add semantics
      └─ envpool_train_Gamma5.toml    pulse cadence, command distribution,
          │                           initial_height_noise, curriculum off
          └─ envpool.toml             action limits, residual scales
              └─ ../../default/control_params.toml
                  └─ simulation.toml
```

Values that matter and are inherited rather than set per run:
`external_force_type = "velocity"`, `external_push_semantics = "add"`,
`residual_xy_scale = 0.5`, `force_xy_limit = 50.0`, `force_z_max = 250.0`,
`policy_linear_limit = 0.5`, `policy_yaw_limit = 0.3`,
`initial_height_noise = 0.03`.

---

## 5. The disturbance sampler

Both candidates use the **cardinal** sampler
(`MdlSimDriver.cc:1988`), not the box sampler the `v1` lineage used. This is the
single most consequential design difference between the two lineages.

**Box** draws all three axes independently every pulse and applies them
together. With `external_force_max = [1, 1, 0]` — v1's setting — every pulse is
a diagonal kick in the xy-plane, the z axis is never disturbed at all, and one
shared ceiling has to serve six directions whose measured 50 % cliffs span
1.95 to 4.50 m/s.

**Cardinal** picks one of six axis-aligned directions per pulse, then a
magnitude from *that direction's own* ceiling:

- direction index `d ∈ [0,5]`, mapped `axis = d/2`, `sign = +1 if d even else −1`,
  giving `0→+x (fwd), 1→−x (back), 2→+y (left), 3→−y (right), 4→+z (up), 5→−z (down)`
  — which is the order `external_force_impulses` takes;
- 20 % of pulses are skipped entirely (`external_force_noforce_probability`);
- of the rest, 75 % draw a fraction `U(0.5, 1.0)` of the ceiling and 25 % draw
  `U(0, 0.5)`, concentrating exposure near the ceiling rather than scattering it.

Cadence is `on 0.2 s / off 1.4 s`, i.e. a pulse every 1.6 s, about six per
10 s episode, each a freshly drawn direction.

**Units caveat.** The field is named `external_force_impulses` and its
validation message says N·s, but under `external_force_type = "velocity"` the
on-duration denominator is 1.0, so **the configured values are velocity kicks in
m/s**, not impulses.

`external_force_cardinal` and `external_force_curriculum_enable` are mutually
exclusive by construction — the cardinal ceilings are not touched by the
curriculum scale, and accepting both would let a config advertise a curriculum
that silently does nothing. The curriculum is therefore off in both candidates;
the widening was done by hand, one config per width.

### Ceilings relative to measured capability

Because 75 % of draws land in `[0.5c, c]`, the ceiling-to-cliff ratio decides
how often a pulse exceeds what the robot can actually survive:

| ceiling | above-cliff pulses per ~6-pulse episode |
|---|---|
| ≤ 1.0× cliff | 0.0 |
| 1.1× | 0.7 |
| 1.3× | 1.7 |
| 1.5× | 2.4 |

`v5_c1` at 2.0 m/s sits below every cliff except `left`/`right`; `v8` at 3.0 sits
at roughly 1.1–1.3× for `fwd`/`left`/`right`/`up` and below for `back`/`down`.

---

## 6. PPO configuration

Read from the checkpoint zips; identical in both except the learning rate.

| | |
|---|---|
| algorithm | PPO (stable-baselines3), `--adaptive-lr 0` |
| learning rate | `v5_c1` 1e-5, `v8` 1e-6, fixed — no schedule |
| `target_kl` | 0.01 |
| `n_steps` | 512 |
| `batch_size` | 1024 |
| `n_epochs` | 10 |
| `gamma` | 0.995 |
| `gae_lambda` | 0.97 |
| `vf_coef` | 1.0 |
| `ent_coef` | 0.01 |
| `max_grad_norm` | 0.1 |
| `normalize_advantage` | True |
| seed | 0 |
| net_arch | `pi [256, 128]`, `vf [256, 128]`, Tanh, orthogonal init |
| `log_std_init` | −3.0 (std 0.050) |
| std clamp | `--std-min 0.05`, `--std-max 0.30`, re-applied every iteration |

**`v8`'s 1e-6 stage barely moved the weights.** It ended with
`clip_fraction = 0.022` and `approx_kl = 0.0013` against a `target_kl` of 0.01 —
roughly 8× below the update budget, versus 0.117 and 0.0024 at 1e-5. Its null
ladder result should therefore not be read as "1e-6 does not help"; the run did
not meaningfully test that. Action std ended at 0.0916 against the 0.30 clamp,
having grown from the 0.050 init, so exploration was neither collapsed nor
capped.

---

## 7. Development evaluation

The values in this section compare development artifacts and, in places,
different simulator builds or truncated grids. They explain model selection;
they are not the final Kim--Rudin--Ours paper result. Final evaluation follows
`docs/controller/docs/ICRA_PAPER_REFERENCE.md`.

Protocol is this project's own; the unitree_rl_gym recipe covers training only.

| | |
|---|---|
| harness | `evaluations/run.py sweep --controllers ours` |
| disturbance | single velocity kick, `--push-semantics add` |
| frame | `body_latched_at_onset` |
| onset | randomised phase after 3 whole gait cycles |
| seed | 42 |
| mode | `--survival-only` (pooled path: one env build, all episodes stepped together) |
| scoring | `common_fall_v1` |
| episodes | 30 per cell |
| grid | 6 directions × 10 rungs, 0.5–5.0 m/s in 0.5 steps, + a no-force control |

`--survival-only` costs the traces and the journal tracking/torque/CoT columns.
It is also what the Rudin arm is forced onto, so the two learned arms remain
comparable to each other. Unlike the September 12 ours ladder it no longer costs
`randomize_init`: initial-condition randomisation now works on the pooled path,
so these cells carry `randomize_init = true` as Kim's do.

Archived cells: `evaluations/results/20260914_v5_c1_n30/`,
`evaluations/results/20260914_v8_lr1e6_n30/`.

### The score, and what it is not

`evaluations/ladder_score.py` counts survived episodes over the fixed grid and
divides. For `v8`: 1027 / 1800 = 57.06 %. No weighting, no normalisation; the
no-force cell is excluded from the total.

The grid is **identical for every model scored**, which is the whole reason it
exists — the climbing ladder in `run_ours_ladder.py` stops at each direction's
first zero, so its cell set depends on the policy and its totals cannot be
compared between checkpoints.

But the absolute number has no physical meaning: it is an unweighted mean over
a rung grid chosen by hand. Adding easy rungs raises every model, adding hard
ones lowers every model. **Report per-direction 50 % cliffs in m/s alongside
it**; those have units and do not depend on the grid.

### Results

Per-direction row survival on the 60-cell grid, with the interpolated 50 %
cliff in m/s:

| model | fwd | back | left | right | up | down | **all** |
|---|---|---|---|---|---|---|---|
| `v5_c1` | 49.0 / 2.68 | 73.3 / 4.17 | 41.0 / 2.32 | 41.7 / 2.30 | 46.7 / 2.54 | 88.3 / 4.50 | **56.67** |
| `v8` | 50.0 / 2.72 | 78.7 / 4.25 | 40.7 / 2.36 | 44.0 / 2.39 | 44.7 / 2.47 | 84.3 / 4.35 | **57.06** |
| `v1` (box, n=100) | 53.8 / 3.07 | 71.4 / 3.95 | 34.9 / 1.95 | 40.4 / 2.40 | 45.9 / 2.49 | 83.2 / 4.50 | **54.93** |

95 % intervals: ±2.3 points on the aggregate at n=30, ±5.7 per direction,
±17.9 on a single cell. At n=100 (v1) these are ±1.3, ±3.1, ±9.8. All assume
independence; within a cell every episode shares a force vector and seed base,
so the true intervals are wider.

### Against the Kim (MPC + WBIC) baseline — read the grid caveat

**Kim's archived ladder stops at 3.5 m/s.** It has 42 cells, not 60. Scoring it
on the 60-cell grid silently drops the three hardest rungs from its denominator
and inflates it. The comparison below restricts every model to the 42 cells Kim
actually has:

| model | fwd | back | left | right | up | down | **all** | 95 % CI |
|---|---|---|---|---|---|---|---|---|
| `v8` | 71.4 | **97.1** | **58.1** | **62.9** | **63.8** | **100.0** | **75.56** | ±2.4 |
| `v5_c1` | 70.0 | **93.3** | **58.6** | **59.5** | **66.2** | **100.0** | **74.60** | ±2.4 |
| `v1` | 74.7 | 90.0 | 49.9 | 57.7 | 65.3 | 96.9 | 72.40 | ±1.4 |
| `kim` | **88.0** | 76.9 | 41.4 | 44.3 | 55.3 | 93.6 | 66.57 | ±1.4 |

```
v8   vs kim   +8.98 pts   z = 6.36
v5c1 vs kim   +8.03 pts   z = 5.63
v1   vs kim   +5.83 pts   z = 5.82
```

Both candidates beat the MPC baseline in **five of six directions**, decisively.
Kim wins `fwd` by a wide margin (88.0 vs 71.4) — consistent with the
foot-placement mechanism recorded in `docs/` and with the `kPRelMax` question in
§8. Kim's `down` cliff is not computable: it never drops below 50 % within its
own ladder.

Kim's archive also predates the `push_semantics` metadata field, so those cells
cannot be extended with `--skip-existing`; and its commit describes it as the
**set**-semantics ladder, while both candidates were trained and evaluated under
**add**. That is a real protocol mismatch and must be resolved — by a Kim
re-run under `add` — before the table above goes into a paper.

---

## 8. Development observations

**Established within this development archive.**

1. Cardinal training raises lateral robustness. `left` goes from v1's 1.95 m/s
   cliff to 2.32–2.36 for both candidates — roughly +0.4 m/s, about 2× the
   per-direction interval, and the same direction of effect in every cardinal
   model trained (41–45 % row survival versus v1's 34.9 %).
2. Training metrics do not predict the ladder. `v4_card_b` trained at fall 0.823
   and reward 348 yet scored **above** `v4_card_a`, which trained at fall 0.059
   and reward 705. The training disturbance is far harsher than the evaluation's
   single kick, so a high training fall rate measures task difficulty, not
   policy quality. Do not use it to select checkpoints.

**Not established — do not state these as results.**

1. **`v5_c1` versus `v8`.** 0.39 points apart, CI ±2.3. Cliffs agree within the
   grid resolution. They are the same policy as far as this evaluation can tell.
2. **Historical effects attributed to `kPRelMax`.** Under the *box* sampler the
   0.30 models lose `fwd` badly (43.7 %, 38.3 % vs v1's 53.8 %, z = 3.1 and 4.8).
   Under the *cardinal* sampler they recover: `v5_c2` reaches 53.7 % (z = 0.04
   against v1) and `v8` 50.0 % (z = 1.16). The clamp is confounded with the
   sampler. The current proposed path uses 0.30 to match Kim's existing
   `p_rel_max = 0.3`; this is parity between equivalent method-specific limits,
   not a parameter applied to Kim. The old comparison cannot isolate the clamp.
3. **Whether the 2.0 or 3.0 ceiling is better**, and whether the 1e-6 stage
   helped. Both inside the noise, and `v8` changed ceiling and learning rate
   together so neither is attributable.
4. **Ceiling height in general.** Measured points: 1.3× cliff → 54.28,
   ~0.8× → 56.67, ~1.1× → 57.06. The spread is 2.8 points against a ±2.3
   interval. Suggestive at best.

**Known failure mode, recorded so it is not repeated.** A single jump to
`external_force_max = [5, 5, 5]` on the box sampler collapsed the policy
outright — `is_fall_mean` pinned at 1.000 for 1.7 M steps, reward flat at ~137
against 724. All three axes draw independently, so that setting is a ~5 m/s
*combined* kick, 8.7 m/s worst case, about twelve times an episode, against a
policy that died at 5.0 m/s from one. Preserved at `data/v2_555_collapsed/`.

---

## 9. Reproducing

Current paper recipe:

```bash
cd envpool
bash run_ramp123.sh
```

The command trains seeds 0, 1, and 2 serially for 85M interactions and then
evaluates them. Before final paper collection, replace any adaptive climbing
ladder in the driver with the single predeclared grid and multi-evaluation-seed
protocol in `docs/controller/docs/ICRA_PAPER_REFERENCE.md`.

Historical development stages:

```bash
# training — the final stage of each candidate
cd envpool
bash run_v5_continue.sh      # v5_c1  (14M @ 1e-5, card_c, from v4_card_b)
bash run_v8_lr1e6.sh         # v8     (10M @ 1e-6, card_f, from v5_c1)

# evaluation — 60-cell fixed grid, n=30
cd quadcontrol/evaluations
python3 run.py sweep --controllers ours --disturbance velocity \
  --push-semantics add --force-frame body_latched_at_onset --seed 42 \
  --runs 30 --survival-only --run-dir <NAME> \
  --rl-model-ours /app/envpool/data/v8_lr1e6/quadruped_ppo_model.zip \
  --dirs fwd,back,left,right,up,down --impulses 0.5,1.0,1.5,2.0,2.5,3.0,3.5
python3 run.py sweep ... --no-noforce --impulses 4.0,4.5,5.0    # same flags
python3 ladder_score.py <NAME>
```

`run_ours_ladder.py` extends each direction until zero survival. Use it for
developmental range finding only: because it can produce different grids, it
does not define the final controller comparison.

---

## 10. Remaining paper work

1. Finish and archive three independent current-recipe training runs, retaining
   checkpoint and VecNormalize pairs so an earlier checkpoint can be selected.
2. Freeze one common velocity ladder and a multiple-evaluation-seed schedule,
   then evaluate every selected learned seed and Kim at n=100 per cell.
3. Aggregate learned-policy results across training seeds and keep
   episode-level uncertainty separate.
4. Collect the nominal-locomotion tracking, torque, energy, and cost-of-
   transport metrics needed to test the no-sacrifice part of the main claim.
5. Replace every provisional v9 value in paper tables with the selected
   three-seed current-recipe result.
