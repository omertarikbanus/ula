# Todo

Open tasks; proof and details in [`OPEN_ISSUES.md`](OPEN_ISSUES.md). Tick or
delete when done.

- [x] Commit the parallel-mode work, `docs/truba.md` and the estimator
      observations pilot (`QuadrupedWBC-v2`, `rollout.py`,
      `calibrate_contact.py`, train/eval plumbing,
      `experiments/estimator_obs_pilot.sh`, its design and plan docs);
      committed as 9d87d8c and bcff264.
- [ ] HR knee-limit posture: both fixes are in the working tree, uncommitted
      (OPEN_ISSUES). `pi_00_0100` trained and checked (POLICIES.md); next:
      the full paper sweep, then the estimator's joint-limit handling.
- [ ] Re-collect Kim on this build before comparing against it: the new knee
      floor also acts in MPC+WBIC.
- [x] Task 5: run the pilot (done 2026-12-11, all 8 single-seed, `experiments/POLICIES.md` family 01; no condition differs from B by 3.3 points)
- [ ] (old note) Task 5: run the pilot (`experiments/estimator_obs_pilot.sh`; TRUBA
      ~690 core-h in parallel mode (the default; ~1,190 with
      `--no-parallel-mode`), measured in
      `docs/truba.md`).
- [x] Reproduce Epsilon s0 on the new stack: 261208_epsrepro_pfix_s0, sweep
      76.98 vs 77.43 (after fixing parallel mode, d7b4b31).
- [ ] Optional: reproduce Epsilon s1 and s2 (paper: 77.29 ± 1.15 over 3 seeds).
- [ ] Optional: trace why Epsilon s0 loses 11 points on left on the new build.
- [ ] Training campaign on TRUBA (parallel mode, the default). Outside debug,
      jobs take 56 cores; run two 28-core trainings per job.
- [x] Fix or drop the deferred parallel-mode review findings.
- [ ] Find the ~60 s startup delay in TRUBA jobs.
- [ ] Find why a second `QuadrupedWBC-v0` env in one process crashes.
- [ ] Optional: vectorize `VecAdapter.step_wait` (with a faster update).
- [ ] Optional: EnvPool async stepping, if simulation becomes the bottleneck.
- [ ] Optional: `--adaptive-lr` support in parallel mode.
