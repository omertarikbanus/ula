# Todo

Open tasks; proof and details in [`OPEN_ISSUES.md`](OPEN_ISSUES.md). Tick or
delete when done.

- [x] Commit the parallel-mode work, `docs/truba.md` and the estimator
      observations pilot (`QuadrupedWBC-v2`, `rollout.py`,
      `calibrate_contact.py`, train/eval plumbing,
      `experiments/estimator_obs_pilot.sh`, its design and plan docs);
      committed as 9d87d8c and bcff264.
- [x] HR knee-limit posture: fixed (9404bc8); `pi_00_0100` sweeps 82.0.
- [ ] Estimator: handle an active joint limit (design discussed, not started).
- [ ] Re-collect Kim on this build before comparing against it: the new knee
      floor also acts in MPC+WBIC.
- [x] Task 5: run the pilot. Done 2026-12-11: all 8 conditions, one seed
      each (`experiments/POLICIES.md`, family 01); none differs from B by
      the 3.3-point threshold.
- [x] Reproduce Epsilon s0 on the new stack: 261208_epsrepro_pfix_s0, sweep
      76.98 vs 77.43 (after fixing parallel mode, d7b4b31).
- [ ] Optional: reproduce Epsilon s1 and s2 (paper: 77.29 ± 1.15 over 3 seeds).
- [ ] Optional: trace why Epsilon s0 loses 11 points on left on the new build.
- [ ] Training campaign on TRUBA (parallel mode, the default). Outside debug,
      jobs take 56 cores; run two 28-core trainings per job.
- [x] Fix or drop the deferred parallel-mode review findings.
- [ ] Find the ~60 s startup delay in TRUBA jobs.
- [ ] Find why a second `QuadrupedWBC-v0` env in one process crashes.
- [ ] Uneven-ground study: `pi_02_0100`-`0300` trained and tested
      (`experiments/POLICIES.md`, family 02). On 12 cm bumps with pushes the
      estimate falls 12.5 % vs the schedule's 18.6 % (z -3.0), one seed each.
      Next: seeds 1 and 2 of each policy, after the owner's OK.
- [ ] Optional: vectorize `VecAdapter.step_wait` (with a faster update).
- [ ] Optional: EnvPool async stepping, if simulation becomes the bottleneck.
- [ ] Optional: `--adaptive-lr` support in parallel mode.
