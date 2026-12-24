# Todo

Open tasks; proof and details in [`OPEN_ISSUES.md`](OPEN_ISSUES.md). Delete
when done.

- [ ] Estimator: handle an active joint limit (design discussed, not started).
- [ ] Re-collect Kim on this build before comparing against it: the new knee
      floor also acts in MPC+WBIC.
- [ ] Optional: reproduce Epsilon s1 and s2 (paper: 77.29 ± 1.15 over 3 seeds).
- [ ] Optional: trace why Epsilon s0 loses 11 points on left on the new build.
- [ ] Training campaign on TRUBA (parallel mode, the default). Outside debug,
      jobs take 56 cores; run two 28-core trainings per job.
- [ ] Find the ~60 s startup delay in TRUBA jobs.
- [ ] Find why a second `QuadrupedWBC-v0` env in one process crashes.
- [ ] Uneven-ground study: `pi_02_0100`-`0300` trained and tested
      (`experiments/POLICIES.md`, family 02). On 12 cm bumps with pushes the
      estimate falls 12.5 % vs the schedule's 18.6 % (z -3.0), one seed each.
      Next: seeds 1 and 2 of each policy, after the owner's OK.
- [ ] Optional: vectorize `VecAdapter.step_wait` (with a faster update).
- [ ] Optional: EnvPool async stepping, if simulation becomes the bottleneck.
