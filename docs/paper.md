# Paper protocol

Reproduce, compare and cite the three methods using the same evaluation conditions.
To review archived curves from the host repo root:

```bash
read -r -p 'Results folder name: ' RUN
python3 evaluation/plot.py --test "$RUN"
```

Expect the curves, heatmap and overall plot in the analysis directory. Use the raw
summaries and seed-level data for reported numbers. See [Evaluation](evaluation.md)
to collect a run.

The contribution is task-space residual learning over an explicit gait scheduler, footstep
planner and WBIC. Compare exactly these three methods:

| Key / stored tag | Label | Method |
|---|---|---|
| `kim` / `wbic` | Kim et al. | Convex MPC, footstep planning and WBIC (no learned policy) |
| `rudin` / `rl_rudin` | Rudin et al. | 12-action PPO → fixed joint PD at 50 Hz |
| `ours` / `rl_ours` | Ours | 25-action PPO at 100 Hz → gait/planner/WBIC at 500 Hz |

The proposed recipe is Epsilon: 85 M interactions per seed (0–2), 54 observations,
the wider six-direction additive distribution and the settings in [Training](training.md).
The recorded paper policies' curriculum timing must not be inferred from the current
TOML: the results and the current clock are described in [open issues](open-issues.md#paper-and-estimator).
Rudin uses the two-stage recipe above, including the height penalty in the second stage.
At 4,096 envs × 24 steps per iteration it uses 147.456 M + 49.152 M = 196.608 M
interactions per seed. Specify this full budget when comparing training efficiency.
The official checkpoints are `model_500.pt` in `rudin_add_height/v1_seed{1,2,3}` under
the artifacts directory; pass the selected path explicitly. Their observed nominal
heights are 0.304, 0.298 and 0.286 m; model-based nominal height is 0.32 m.

**Fixed-grid protocol:** same Go2 plant, torque limits, friction, initialization, survival
rule, three-cycle onset and body-latched additive pushes. Test each of six directions at
0.5–5.0 m/s in 0.5 m/s steps, 100 episodes per direction × magnitude × training seed.
Use eval seed identifiers 100–115 for final data collection; their allocation per cell
remains undecided. The command with `--seed 100` is the single-base-seed sweep used for
reproduction, not a definition of that allocation. Report curves first, per-direction
c50 second, and the fixed-grid survival aggregate third. The experimental unit for a
learned method is the independently trained policy; do not treat pooled episodes as seeds.

Archive each exact checkpoint, normalizer, manifest, revisions, resolved configs, binary
hash and raw cells. Use one designated completed checkpoint per seed across directions.
Method-specific training rates and disturbance distributions can differ. Do not combine
adaptive ladders, different scoring rules, force pulses, or different plants in the same
comparison. Recollect Kim for this build: a shared WBIC knee change affects Kim even though
it uses its own footstep clamp.

Nominal operation is a separate undisturbed trial anchored at 0.7 m/s forward
(the sweep's default command is 0.8 m/s). It measures tracking, torque/rate,
energy and mechanical cost of transport. Confirm lateral/yaw commands, duration,
trial count, initialization/seeds and a quantitative no-sacrifice criterion before
collection. For efficiency report interactions, wall clock and CPU/core/thread context;
decide whether to rerun on matched compute. Pick the completed Epsilon checkpoint and
normalizer per seed. Update the thesis architecture figure to 54/25 rather than 46/24;
the three-panel figure versus a focused proposed-pipeline figure is undecided.

| Grid survival, 60 cells | MuJoCo 3.11/Bazel check, n=10 per cell | Paper, n=100 |
|---|---:|---:|
| Ours, seeds 0–2 | 79.56 ± 1.77% | 77.29 ± 1.15% |
| Rudin, seeds 1–3 | 54.06 ± 5.83% | 54.01 ± 5.55% |
| Kim | 49.33% | 50.35% |

These are cross-build checks, not new controlled results. In the n=10 check, Kim→Ours
lateral c50 is 2.50→4.25 m/s left and 2.30→4.17 right (paper: 2.26→4.19 and 1.96→3.80).
For thesis force pulses (4–72 N·s), Kim's J50 intervals overlap in five directions
(e.g. forward 44.0 vs 43.3 N·s); backward differs (61.5 vs 49.2 N·s) with a different
controller and height-band scoring. The thesis 46-input checkpoint does not match this
interface. Nominal check: Kim 0.76 m/s and CoT 0.45 vs thesis 0.81 m/s and 0.41; Ours
CoT 0.97 vs paper 0.95. Keep these reference comparisons separate from the final study.

## Common errors

- **A force chart looks comparable:** check the units and the scoring rule first.
  Force-pulse J50 and additive-velocity c50 are different experiments.
- **A policy appears under several evaluation seeds:** count it as one trained replicate.
- **A past sweep has no effort metrics:** check the
  [Rudin trace restriction](evaluation.md#survival-metrics-and-figures) before claiming nominal parity.
