# Open issues

Living list: add an issue with its proof when found, delete it when fixed.
Tasks live in [`todo.md`](todo.md).

## Training

**Slow startup on TRUBA.** About 60 s passed between the start of
`main()` and the manifest write (the git-provenance step) in jobs 7151511 and
7152317, against 4 s in job 7150719. Proof: tb event-file vs manifest mtimes
in `~/scratch/ula/{speed28_tt28,speed28_parallel}` on TRUBA. Cause unknown.

**Second env in one process crashes.** Creating a `QuadrupedWBC-v0` EnvPool
after closing one in the same Python process kills the process with no error
message (2026-12-07, laptop: a loop over `batch_size` values printed only the
first result; one process per env worked). Training creates one env and is
unaffected.

**SB3 collection overhead.** Rollout collection through `VecAdapter`/SB3 costs
about 3 s of a 15.7 s round on TRUBA and 5 s of 42 s on the laptop, compared
with stepping EnvPool with the policy and no SB3 (12.6 s and 37.2 s). Main
suspect: the per-env Python loop in `src/training/common/vec_adapter.py`
(`step_wait`). In parallel mode learning (~15 s) is as long as the simulation,
so this pays off only together with a faster update.

## Epsilon on the new stack

**The new build moves Epsilon s0's sweep by -1.1 points, mostly on left.**
Paper protocol (6 dirs x 0.5-5.0 m/s, n=100, eval seed 100): recorded 77.43,
this build 76.33 (`data/evaluation/results/261208_full_eps_s0`). Per direction
(paper -> new): fwd 81.1 -> 79.5, back 95.0 -> 94.2, left 81.9 -> 70.4, right
74.4 -> 75.5, up 65.0 -> 68.5, down 67.2 -> 69.9. Left c50 4.25 -> 3.67 m/s.
v0 is bit-identical to pass-2 HEAD, so the shift comes from the stack change
(MuJoCo 3.11, EnvPool 1.2.8, Bazel build). A repro trained on this build
(`261208_epsrepro_pfix_s0`) scores 76.98 (left 76.1), so retraining recovers
most of it. Cause not traced.

## Estimator observations pilot

Evidence from Task 2/3 of `docs/controller/docs/ESTIMATOR_OBSERVATIONS_PLAN.md`
(Epsilon seeds s0-s2 copied to `data/epsilon_s{0,1,2}`, wheel built from the
working tree). The reports named below are in the gitignored
`data/estimator_obs_pilot/tonight_2026-12-07/`.

**All three Epsilon seeds ride the HR knee at its joint limit.** 94-98 % of HR
stance is within 0.05 rad of the MJCF lower limit 0.838 rad (knee median
0.75-0.78 rad; the other legs 0-1 %). The estimator has no joint-limit torque,
so HR's estimated F_z carries ~100 N bias (est/true corr 0.005-0.099 vs
0.80-0.88 on the other legs) and est_body a ~-100 N y bias (unpushed mean
(4.7, -101, -62) to (6.0, -126, -77) N; Task 2 checks 3 and 4 fail). Noise
reseed (`truth_noise_seed` 315, `sensor_noise_seed` 1002): unchanged (95.4 ->
95.2 %). Mirror test: the limp moves to HL (85 % near limit) with equal reward
(0.8886 vs 0.8893) and survival, so the asymmetry is learned, the env is
symmetric. Pilot risk: B/E1/E2 may learn the same limp, which confounds H1/H2.
Proof: `task-2-report.md` "Follow-up" sections, `data/tmp/t2/hr/`.

The Epsilon repro (`261208_epsrepro_pfix_s0`) has the same limp (HR 93 % of
stance below 0.888 rad). Fixes in the working tree (2026-12-11, uncommitted),
being trained as `pi_00_0100` (`experiments/POLICIES.md`):
- **Controller:** the WBC knee floor moved from 0.3 rad to the URDF limit
  + 0.05 rad (`WBC_Ctrl.cpp`). On the existing policies, not retrained: HR
  stance below the floor 92 -> 52 % (Epsilon s0) and 93 -> 42 % (repro), HR
  median 0.76 -> 0.88-0.90 rad, no falls, no torque chatter. The knee still
  reaches 0.63 rad (1 % quantile): the stretched leg, not the motor, loads the
  soft MJCF limit. Push check, Epsilon s0, 6 directions x 2/3/4 m/s, n=100,
  paired seeds: 82.1 -> 80.4 %, all at 4 m/s. The floor also fires in Kim
  (front knees reach 0.73-0.85 rad while walking): walk distance unchanged
  within 0.02 m, no falls, but Kim runs are no longer identical to HEAD.
- **Reward:** minus 1.0 per rad a knee is below 0.932 rad (legged_gym joint
  limits, 90 % soft range, `KneeLimitPenalty` in `quadruped_wbc.h`). Checked:
  same motion, reward lower by exactly the penalty. The existing policies
  would pay 0.11-0.15 per step (13-16 % of their reward).
Proof: `data/limitfix/` (`REPORT.md`, rollouts, `scripts/`).

**Noise streams ignore `--seed`.** `_truth_noise_rng` is seeded from
`truth_noise_seed` alone (`MdlStateEstimator.cc:428-430`), so every env,
episode and seed sees the same noise sequence; the force and sensor-noise
streams use `external_force_seed + env_id` and `sensor_noise_seed + env_id`
(`MdlSimDriver.cc:637`, `:1727`). Seed-to-seed spread (and the 3.3 pp
yardstick) is probably underestimated. Pre-existing (HEAD). Proof: observed
yaw at steps 0, 1, 2 is identical in every env and episode (`advisor-notes.md`
Q9).

**`footContactState` misses calf-mesh load.** It counts only the foot spheres,
which carry 37.8 % of m*g while walking (knee body: all of it). v2 uses
knee-body forces; v1 and `quadruped_pd.h` still use `footContactState`, whose
duty factor differs by 1-4 pp. Pre-existing. Proof: `task-2-report.md`
check 6 (sphere-only sum 55.63 N).

**v2 overhead (mostly resolved).** Previously 1,711 vs 3,741 steps/s on v0
(2.2x slower, ~110 h for eight 85 M runs on the laptop; `task-2-report.md`
check 5) from the per-tick `JacobiSVD` in `_GetDisturbance`. Skipping the
stacked solve when neither `est_foot` nor `est_body` is observed (6 of 8 pilot
conditions) brings v2 to 3,702 steps/s (`step_only`, 256 envs, on par with v0's
3,645-3,855 steps/s). Replacing `JacobiSVD` with a `double` `A^T A`
eigensolver brings `est_foot,est_body` from 1,723 to 3,119 steps/s (1.81x
faster; ~15-19% below v0).

**Estimator force solve: options.** Compared on 500 real rollout `A_con`
matrices (54x30, `sigma_min >= 0.025`), 500 synthetic 60x30 matrices per
`sigma_min` (`-O2 -DEIGEN_DONT_VECTORIZE`), and 256-env 100k-step `v2`
`est_foot,est_body` rollouts (`step_only`):

| Solver | us/solve (real) | v2 sps | Normal states vs old SVD | `sigma_min` in `3e-4..1e-3` | In code |
|---|---:|---:|---|---|---|
| `JacobiSVD` (old) | 303.3 | 1,723 | reference | reference (`sigma > 1e-3`) | no |
| `BDCSVD` (`sigma > 1e-3`) | 216.9 | 2,069 | med 7.9e-6, max 4.1e-5 | 0/500 rank diff, max <= 1.8e-5 | no |
| `COD` (`1e-3 / max‖col‖`) | 29.1 | 3,213 | med 6.8e-6, max 4.2e-5 | 54-500/500 rank diff, max <= 1.2e3 | no |
| Eigen of `A^T A` (`double`) | 51.9 | 3,119 | med 6.8e-6, max 4.0e-5 | 0/500 rank diff, max <= 1.1e-5 | **yes** |

COD was tried first and rejected after review: its cutoff applies to the
pivots of a column-pivoted QR, not to singular values, so when `sigma_min` lies
in `3e-4..1e-3` (e.g. a nearly straight knee or a leg in the air during a fall)
it keeps a direction the SVD drops and the estimate differs by up to ~1,200x
(clamped to ±500 N in the observation). The chosen solver keeps exactly the
SVD's rule (`sigma > 1e-3`). In a knife-edge test (`sigma_min` 0.999e-3 to
1.003e-3, 400 trials each) it matched an exact double SVD every time; the old
float SVD itself flips within ±2e-7 of the cutoff. End to end vs the old SVD
(Epsilon s0, 4 envs x 1500 steps): robot motion and rewards bit-identical,
est_foot max |Δ| 0.027 N, est_body 0.008 N, force balance −0.4349 % in both.
`testDisturbanceSolveAgreement` (`test_disturbance_estimator.cc`) pins it: it
fails on COD in 4 cases and passes on the chosen solver. Only E1 and E2 run
this solve; the other 6 conditions skip it. Proof:
`data/estimator_obs_pilot/review_2026-12-07/` (`cpp-report.md` "Speedups" and
"Fix wave"; `solver/` holds the benchmark and both review test programs).

**Known estimator limits (accepted for the pilot).** The estimated foot point
differs from the calf-hull contact (est F_z 1-10 % low); kick spikes in the leg
forces cause contact-detector errors at kick onset (22 % vs 9.6 % overall).
Proof: `task-3-report.md`.

## Not implemented (decisions, with numbers in `docs/PARALLEL_MODE.md`)

- EnvPool async stepping: +14 % raw simulation on TRUBA, ~1 s per round in
  parallel mode; needs a custom rollout loop.
- `--adaptive-lr` in parallel mode (the default): refused; needs the controller on the
  learner side and retuned KL thresholds.
