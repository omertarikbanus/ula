# Todo

Open tasks; proof and details in [`OPEN_ISSUES.md`](OPEN_ISSUES.md). Tick or
delete when done.

- [ ] Commit the parallel-mode work, `docs/truba.md` and the estimator
      observations pilot (`QuadrupedWBC-v2`, `rollout.py`,
      `calibrate_contact.py`, train/eval plumbing,
      `experiments/estimator_obs_pilot.sh`, its design and plan docs); all
      uncommitted, waits for the owner's go-ahead.
- [ ] Owner decides before Task 5: noise seeding (see OPEN_ISSUES) and the HR
      posture: fix or accept and record per-condition near-limit share and
      unpushed est_body mean.
- [ ] Task 5: run the pilot (`experiments/estimator_obs_pilot.sh`; TRUBA
      ~690 core-h in parallel mode (the default; ~1,190 with
      `--no-parallel-mode`), measured in
      `docs/truba.md`).
- [ ] Training campaign on TRUBA (parallel mode, the default).
- [x] Fix or drop the deferred parallel-mode review findings.
- [ ] Find the ~60 s startup delay in TRUBA jobs.
- [ ] Find why a second `QuadrupedWBC-v0` env in one process crashes.
- [ ] Optional: vectorize `VecAdapter.step_wait` (with a faster update).
- [ ] Optional: EnvPool async stepping, if simulation becomes the bottleneck.
- [ ] Optional: `--adaptive-lr` support in parallel mode.
