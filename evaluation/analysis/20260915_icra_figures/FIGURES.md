# ICRA result figures — what each one is, and how to use it

**Audience: another agent or author who has not seen this study.** Read this
before citing, editing, or regenerating any figure here. The authoritative
result of record is [`docs/EPSILON_PROPOSED_MODEL.md`](../../../docs/EPSILON_PROPOSED_MODEL.md);
the authoritative study definition is
[`docs/ICRA_PAPER_REFERENCE.md`](../../../docs/ICRA_PAPER_REFERENCE.md). If this
file and those disagree, those win and this file is stale.

Generated 2026-09-15 by `make_figures.py` from the archived evaluation cells.
Nothing here is hand-drawn or hand-typed: re-running the script re-reads
`evaluations/results/` and overwrites all four PDFs.

---

## 0. The study, in the amount you need to read a figure

Three controllers are compared on **push recovery** on a Unitree Go2 in
MuJoCo. A disturbance is an instantaneous **additive velocity change** applied
to the base (`--push-semantics add`, frame `body_latched_at_onset`): the kick
superposes on whatever the robot is already doing, rather than overwriting it.
An episode **survives** if the robot never trips the `common_fall_v1` criterion
within the horizon.

| arm | what it is | paper name |
|---|---|---|
| `ours` | learned GRF residuals executed by a whole-body impulse controller (WBIC) | the proposed controller |
| `kim` | convex-MPC + WBIC, model-based, no learning | Kim et al. |
| `rudin` | end-to-end RL, direct joint PD targets | Rudin et al. |

**The evaluation grid is fixed**: six cardinal directions
(forward, backward, left, right, up, down) × ten magnitudes
(0.5 … 5.0 m/s in 0.5 steps) = **60 cells**, **100 episodes per cell**. A cell's
value is the percentage of its 100 episodes that survived. The **grid score**
quoted throughout is the unweighted mean of all 60 cells.

**The unit of replication is the training seed, not the episode.** The proposed
controller and Rudin each have three independently trained seeds; Kim is
model-based and has one. Three seeds × 100 episodes is **n = 3** for comparing
methods, not n = 300. Two different uncertainties therefore appear in these
figures and must not be conflated:

- **seed SD** — spread across independently trained policies. Shown as bands
  (Fig. 1) and available per cell (Fig. 3's table twin). This is the one that
  matters for "does the method reproduce".
- **episode binomial** — ±9.8 pp per cell at n = 100. Never drawn, because it
  is roughly constant across every cell and would obscure the seed spread. Quote
  it in prose when discussing a single cell.

---

## 1. `fig1_survival_by_direction.pdf` — the main result

**Double column** (7.16 in × ~3.5 in). This is the figure the paper's results
section is built around; everything else is a summary of it.

- **Six panels**, one per cardinal direction, sharing both axes so panels can be
  compared against each other by eye.
- **x**: push magnitude, 0.5–5.0 m/s. **y**: survival, 0–100 %.
- **Three lines**: proposed (blue, circles), Kim (orange, squares), Rudin
  (green, triangles). Markers are redundant with colour on purpose — the figure
  must survive greyscale printing and colour-vision deficiency.
- **Shaded band** = ±1 SD across training seeds. Kim has one seed and so has no
  band; its line is a point estimate.
- **Horizontal hairline at 50 %** is the cliff threshold. The panel title gives
  **the proposed controller's** cliff `c50` for that direction — *not* all three
  arms' (all three are in Fig. 2).

**What it supports.** The proposed controller dominates both baselines in five
of six directions across essentially the whole magnitude range, and the
separation opens up above ~2.5 m/s. Below 2.5 m/s every arm is near-saturated,
so that region carries no discriminative information.

**What it does not support.** `down` is the one direction where the proposed
controller does *not* clearly dominate — Rudin's cliff there is slightly
further out (3.80 vs 3.67). Do not describe the result as a clean sweep.

---

## 2. `fig2_cliff_by_direction.pdf` — the summary

**Single column** (3.5 in × ~3.0 in). The compact version of Fig. 1, for
placing beside body text.

- **Grouped horizontal bars**, six direction groups × three arms, proposed
  first in each group.
- **x**: the **50 % survival cliff** `c50` in m/s — the magnitude at which the
  controller fails half the time. Computed by **linear interpolation between the
  two grid rungs that straddle 50 %**, not by fitting a curve. Longer is better.

**The censored bar.** The proposed controller's *backward* cliff is drawn
half-tone, to 5.0, with an arrow and the label `>5.0`. Its survival never drops
below 50 % anywhere on the grid (it is 70.3 % at 5.0 m/s), so the true cliff is
**outside the measured range**. Treat it as right-censored: it is a lower bound,
and any statistic computed over cliffs must say how it handled that bar.

**Read `c50` as a summary, never as a replacement for Fig. 1.** It compresses a
ten-point curve to one number and hides curve shape. Rudin's *forward* curve is
the worst case: it is non-monotone across seeds (it dips to 34 % at 3.5 m/s then
returns to ~53 %), so its 3.14 crossing is a nominal value, not a clean cliff.

---

## 3. `fig3_ours_survival_grid.pdf` — every measured cell

**Double column** (7.16 in × ~2.0 in). The proposed controller only.

- **6 × 10 heatmap**, three-seed mean, one cell per grid cell, value printed in
  the cell. Sequential single-hue blue ramp, light → dark = low → high survival.
  It is deliberately not a rainbow and has no diverging midpoint: the quantity is
  magnitude, not polarity.
- **It is simultaneously the figure and the table.** Every value is printed, so
  nothing is encoded in colour alone.

**What it shows.** Survival is saturated at 100 % everywhere below 3.0 m/s —
the training ceiling — and all discrimination between directions happens above
it. The vertical axes (`up`, `down`) fall off hardest past that ceiling; `down`
reaches 0.3 % at 4.5 m/s and 0 % at 5.0.

**Per-cell seed SD is not in this figure** (it would double the ink for a
secondary quantity). It is in `docs/EPSILON_PROPOSED_MODEL.md` §4 as a table.
Summary: zero across the entire grid below 3.0 m/s, and never above 14.7 pp
anywhere.

---

## 4. `fig4_checkpoint_progression.pdf` — why 85 M steps

**Single column** (3.5 in × ~2.4 in). Methodological justification, not a
result. Use it in the training-setup section, not the results section.

- **x**: training steps in millions. **y**: grid score.
- **Blue line**: training seed 0 scored at four checkpoints. The 38 M, 50 M and
  72 M points are **n = 30** development ladders; the emphasised final point at
  85 M is the **n = 100** measurement. The n differs along the line — say so in
  the caption if you use it.
- **Three horizontal reference rules**: the two baselines and `v9`.

**On `v9`.** It is the proposed controller's own five-stage predecessor, kept
here as development history. **It is not a fourth method** — the paper has
exactly three. Never promote it to a series in a results figure.

**What it supports.** The score was still rising at 72 M, which is what
justifies training to 85 M rather than stopping earlier. It does **not** show
convergence, and it must not be used to argue that more steps would not help
further.

---

## 5. Design decisions you should preserve if you edit these

**The palette is computed, not chosen.** The three series colours are
`#2a78d6` / `#eb6834` / `#1baf7a`. They pass every colourblind check under
all-pairs viewing (worst simulated-CVD ΔE 9.2 against a target of 8; worst
normal-vision ΔE 24.0 against a floor of 15). **If you change a colour, re-run
the validator** rather than eyeballing it.

**There are three series because there are three methods, and also because a
fourth is not safely distinguishable.** No fourth categorical hue clears the
all-pairs gate on a dark background — the best candidates fail the
normal-vision floor outright (violet↔blue ΔE 9.8, red↔orange 7.1). If you ever
need a fourth arm on one plot, facet it instead of inventing a colour.

**Other conventions**: hairline solid gridlines only (never dashed — dashing
reads as "threshold"); no dual axes anywhere; values labelled selectively rather
than on every point, except in Fig. 3 where the grid *is* the table.

---

## 6. Provenance

| property | value |
|---|---|
| simulator | `431313637a168865c3577692a8aeb365d744dfa7a8d3c734910df403a2e3a71f` (proposed arm) |
| baselines measured on | `81f6ffcd…` |
| proposed models | `epsilon_s{0,1,2}/quadruped_ppo_model.zip`, 85,065,728 steps each |
| evaluation seeds | 100 (seed 0), 101 (seed 1), 102 (seed 2) — never the historical 42 |
| scoring | `common_fall_v1` via `evaluations/ladder_score.py` |

**The two binaries are not a confound, and an earlier version of this repository
wrongly said they were.** `kPRelMax` (`MdlFootstepPlanner.cc:142`) governs the
capture-point clamp on the *learned* arm's footstep prior only. Kim runs
`ConvexMPCLocomotion` with its own separate `p_rel_max = 0.3f`
(`ConvexMPCLocomotion.cpp:330`), a file untouched throughout this study; Rudin
has no footstep planner at all. The 0.15 → 0.30 edit (commit `dfdd18d`, "Match
the learned arm's capture-point clamp to the MPC's") moved **ours onto Kim's
value**. All three arms therefore clamp at an effective 0.30, both baseline
columns are valid as measured, and **no baseline re-run is outstanding.**

### Source runs

| arm | run directories |
|---|---|
| ours | `20260914_epsilon_s{0,1,2}_n100` |
| kim | `20260913_kim_add_n100` |
| rudin | `20260913_rudinaddheight_seed1_n100`, `20260914_rudinaddheight_seed{2,3}_n100` |
| v9 | `20260914_v9_explore_n100_k030` |
| checkpoints | `20260914_epsilon_s0_ckpt{38,50,72}M_n30` (n=30) |

Kim's ladder carries extra rungs above 5.0 m/s (`back` runs to 7.0). The script
reads only the 60 grid cells and ignores the rest; the score is defined on the
fixed grid.

---

## 7. Regenerating and using the files

```bash
cd quadcontrol/evaluations/analysis/20260915_icra_figures
python3 make_figures.py                 # rewrites all four PDFs in place
python3 make_figures.py --outdir /tmp   # or somewhere else
```

Requires matplotlib and numpy; no network, no container, ~2 s. The script
**refuses to plot a partial grid** — if a run is missing cells it exits with the
missing list rather than drawing a misleading figure. It prints the scores it
computed; check them against `docs/EPSILON_PROPOSED_MODEL.md` before using the
output. Expected: `Ours=77.29  Kim=50.35  Rudin=54.01  v9=59.78`, ours per-seed
`77.43 / 76.08 / 78.37`, sd `1.15`.

**Format**: white background, vector PDF, fonts embedded as subsetted TrueType
(`pdf.fonttype = 42`). Type 3 fonts are deliberately avoided — IEEE PDF eXpress
rejects them. Figures 1, 2 and 4 are fully vector; Fig. 3 contains one small
raster for the colourbar gradient, which is harmless at print resolution.

LaTeX, assuming the PDFs sit in `figures/`:

```latex
\begin{figure*}[t]                                % double column
  \centering
  \includegraphics[width=\textwidth]{figures/fig1_survival_by_direction.pdf}
  \caption{Survival rate versus additive velocity disturbance across six
  cardinal directions, $n{=}100$ episodes per cell. Bands are $\pm1$ SD over
  three training seeds; Kim et al.\ is model-based and has a single seed.
  Panel titles give the proposed controller's 50\% cliff $c_{50}$.}
  \label{fig:survival}
\end{figure*}

\begin{figure}[t]                                 % single column
  \centering
  \includegraphics[width=\columnwidth]{figures/fig2_cliff_by_direction.pdf}
  \caption{Interpolated 50\% survival cliff $c_{50}$ per direction. The proposed
  controller's backward cliff is right-censored beyond the measured range.}
  \label{fig:cliffs}
\end{figure}
```

If you need raster previews (slides, review comments):

```bash
for f in *.pdf; do pdftoppm -r 300 -png -singlefile "$f" "${f%.pdf}"; done
```

---

## 8. Known limitations of these figures

1. **Episode-level uncertainty is never drawn.** Only seed spread is. A single
   cell carries ±9.8 pp binomial error at n = 100; two cells differing by less
   than that are not distinguishable.
2. **Kim has one seed**, so its line and bars are point estimates with no
   reproducibility information. It is model-based, so seed variation is not
   defined for it in the same way — but do not present its line as though it
   carried the same evidential weight as the two three-seed arms.
3. **One censored cliff** (proposed, backward) — see §2.
4. **Fig. 4 mixes n = 30 and n = 100** along a single line.
5. **Training envelopes are not matched.** The proposed controller trains
   against a 3.0 m/s six-direction ceiling; Rudin's recipe uses 1.0 m/s
   horizontal pushes. This is a declared deviation. The arms are matched on
   *evaluation* protocol, not on training distribution, and the figures must not
   be captioned as though they were.
