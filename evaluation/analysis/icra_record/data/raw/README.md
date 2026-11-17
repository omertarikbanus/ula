# Raw per-episode data

Verbatim copies of the per-episode output of the two principal runs, so this
record does not depend on anything outside itself.

```
j50_ladder/     principal shared ladder — 6 directions × 7 rungs × 3 controllers
lr_symmetry/    lateral shared ladder   — 2 directions × 5 rungs × 3 controllers
delta_ladder/   privileged-critic variant on the principal ladder — 43 cells
rudin_ladder/   end-to-end RL arm on the principal ladder — 43 cells
```

`rudin_ladder/` pairs cell-for-cell with `j50_ladder/`: same rungs, same seed,
same onset schedule, so its `rl_rudin` cells are directly comparable with that
run's `wbic` and `rl_X`. Its `force_audit.json` carries two extra per-episode
fields, `recipe_fall_in_window` and `survived_recipe_rule`, holding legged_gym's
own termination verdict alongside this record's z-band one.

Those fields are a genuine second scoring of the same episodes, not a censored
one. `_rl_eval.py:202` builds this arm's environment with
`terminate_when_unhealthy=False` unconditionally, so **no Rudin episode ever ends
early** — all 128 in all 43 cells run the full 5.5 s window — and `fell` is
accumulated over that whole window (`_rl_eval.py:353`). Both rules therefore see
every episode to the end. Verified directly: of the episodes where the two rules
disagree, every one reached the full window.

See `../../03_results/rudin_ladder/README.md` for what the disagreement means and
where it runs in each direction.

Each cell directory holds:

| file | contents |
|---|---|
| `summary.csv` | **one row per episode**, ~70 columns; `survived` is the outcome scored by `metrics.py` |
| `force_audit.json` | measured applied force: integrated impulse, duration, per-component min/max, sample count |
| `cell_meta.json` | the cell's provenance — every protocol axis listed in `02_protocol/comparability.md` |

Not copied: `trace_run01.csv`, the raw 500 Hz force trace archived per cell
(102.6 MB across the two runs). `force_audit.json` is computed from it and
carries everything the analysis uses. The traces remain in
`quadcontrol/evaluations/results/<run>/` on the machine that produced them, and
`evaluations/results/` is excluded from version control by the repository's
`.gitignore`.

Everything here is regenerable: the pipeline is bit-for-bit deterministic under
a fixed seed (claim S6), so re-running `../../scripts/task1.py` and
`../../scripts/lr_sym.py` reproduces these files episode for episode.
