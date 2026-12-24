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
unaffected. Not reproduced on 2026-12-19: `test_terrain.py` makes and closes
five WBC envs in one pytest process.

**Spawning far from the origin makes robots fall.** With
`wbc_init_pos_jitter = 1.0` m, 16 of 32 `pi_01_0100` robots fell on flat
ground within 4 s; at 0.3 m none did (2026-12-17,
`data/tmp/bumps_261217/walk.py --ground plane --jitter 1.0`). Cause not found.
The terrain levels avoid it: each robot's ground is redrawn around its spawn
point instead.

**The paper's push schedule is not what the policies trained on.**
`docs/controller/docs/ICRA_PAPER_REFERENCE.md` (ceiling schedule) says 2 m/s
pushes start at 8.1 M steps and 3 m/s at 24.3 M. Until `fix/push-clock` the ramp
counted MuJoCo physics steps, about 11.25 per policy step, so every policy up to
pi_01_0800 switched at about 0.7 M and 2.2 M. Proof:
`data/bughunt/sonnet/05_sim_driver.md` finding 1. The configured stage lengths
now hold, so a new run gets weaker pushes for longer than those policies did.

**`--seed` does not fix the commanded velocities.** The training configs leave
`policy_random_seed = -1` (`envpool.toml`), so `MdlRLCommandSource` seeds them
from `std::random_device`: two runs with the same `--seed` see different
commands. Set it in the sim config for a repeatable run. Proof:
`data/bughunt/sonnet/06_runtime_lifecycle.md` F6.

**A process with the log server on dies after 370-630 episode resets.** SIGSEGV
in rtrobot's `LogServer` listener thread (`_mail_error`); with
`[logserver] enabled = false`, 600 resets run fine. Training configs turn it
off; `envpool.toml` turns it on, so `rollout.py` and serial evaluation are
exposed in long runs. Belongs in rtrobot. Proof: same report, F1.

**The PD env's first observation after a reset shows the wrong pose.**
`QuadrupedPDEnv::Reset` sets the randomised robot state and then reads the state
estimate without a step in between, so the attitude and velocities are those of
the nominal pose. Found by reading, effect not measured
(`data/bughunt/functions/findings.md`, first entry).

**SB3 collection overhead.** Rollout collection through `VecAdapter`/SB3 costs
about 3 s of a 15.7 s round on TRUBA and 5 s of 42 s on the laptop, compared
with stepping EnvPool with the policy and no SB3 (12.6 s and 37.2 s). Main
suspect: the per-env Python loop in `src/training/common/vec_adapter.py`
(`step_wait`). In parallel mode learning (~15 s) is as long as the simulation,
so this pays off only together with a faster update.

## Controller, simulator and estimator

**The force estimator's cut-off works backwards.** `WBIC::_GetDisturbance`
weights the new sample with `exp(-freq * dt)` instead of `1 - exp(-freq * dt)`,
so a higher `contact_consistent_cut_off_freq` filters more. At the default of
500 rad/s the time constant is 4.4 ms instead of 2 ms. Only lag and noise
change, not the steady state. A fix changes what every policy with `est_foot`,
`est_body` or `est_leg` sees, so those need retraining. Proof:
`data/bughunt/sonnet/04_disturbance_estimator.md` F1.

**About 12 % of the physics steps are wasted.** `MdlSimDriver::_integrate` adds
up time in 1 ms steps, which often ends one rounding error short of the 2 ms
target; it then runs a full `mj_step` of about 4e-19 s (2.25 steps per control
period instead of 2). Proof: `data/bughunt/sonnet/05_sim_driver.md` finding 2.

**The MPC controller pulls back to heading 0 while turning.**
`ConvexMPCLocomotion.cpp` sets `_yaw_des = 0` and hands it to the whole-body
controller as the heading target. With a commanded turn rate the body
orientation task therefore works against the turn, while the MPC's own
reference starts from the measured heading. Learned policies are not affected
(`MdlRLLocomotionState.cc` uses the measured heading), and the evaluation never
commands a turn. Found by reading, effect not measured.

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
stance below 0.888 rad). Fixed in 9404bc8, for policies from `pi_00_0100` on
(`experiments/POLICIES.md`):
- **Controller:** the WBC knee floor moved from 0.3 rad to the URDF limit
  + 0.05 rad (`WBC_Ctrl.cpp`). On the existing policies, not retrained: HR
  stance below the floor 92 -> 52 % (Epsilon s0) and 93 -> 42 % (repro), HR
  median 0.76 -> 0.88-0.90 rad, no falls, no torque chatter. The knee still
  reaches 0.63 rad (1 % quantile): the stretched leg, not the motor, loads the
  soft MJCF limit. Push check, Epsilon s0, 6 directions x 2/3/4 m/s, n=100,
  paired seeds: 82.1 -> 80.4 %, all at 4 m/s. The floor also fires in Kim
  (front knees reach 0.73-0.85 rad while walking): walk distance unchanged
  within 0.02 m, no falls, but Kim runs are no longer identical to HEAD.
  Later (`fix/knee-barrier`): below the floor the barrier adds a 100 Nm/rad
  spring to the WBIC torque instead of replacing it, and qdDes >= 0. With
  `pi_00_0100` and 3 m/s pushes, the lowest knee angle went from 0.69 to
  0.85 rad (above the MJCF limit), and HR stance below the floor while walking
  fell from 7 to 2 %.
- **Reward:** minus 1.0 per rad a knee is below 0.932 rad (legged_gym joint
  limits, 90 % soft range, `KneeLimitPenalty` in `quadruped_wbc.h`). Checked:
  same motion, reward lower by exactly the penalty. The existing policies
  would pay 0.11-0.15 per step (13-16 % of their reward).
Proof: `data/limitfix/` (`REPORT.md`, rollouts, `scripts/`).

**Footstep targets move late in the swing (not fixed).** `pi_00_0100` moves
its footstep target 6-12 cm inward in the last ~45 ms of each swing, too late
for the foot to follow, so feet land 3-12 cm from the final target. With the
footstep offsets zeroed they land within 2 cm. Before `fix/footstep-reach`, HR
planned beyond the leg's reach in 11-13 % of steps; its knee reaches the limit
late in stance, as the body passes over the foot, not at touchdown.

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
