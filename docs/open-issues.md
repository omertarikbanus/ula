# Open issues

What is still to do, and the known problems with their evidence. Add an entry with its proof when
you find something, and remove it when it is fixed. Paths under `data/` are local results that are
not part of the repository.

## Todo

- [ ] Close the Go2 readiness gates below before physical motion.
- [ ] Handle active joint limits in the estimator; measure the lag/noise impact of fixing its cutoff.
- [ ] Recollect Kim on the current shared controller and resolve the final paper protocol choices.
- [ ] Enable traced evaluation for official Rudin `.pt` checkpoints for matched nominal metrics.
- [ ] Paused: retrain `pi_02_0200` and `pi_02_0300` with the noise settings of `pi_02_0101`, then repeat
  each family 02 policy with seeds 1 and 2. Until then it is open whether contact sensing helps on bumps.
- [ ] Investigate TRUBA startup overhead and the log-server reset crash.
- [ ] Fix the PD reset observation and tiny MuJoCo integration step; verify the MPC yaw target.
- [ ] Optional: reproduce Epsilon s1/s2, investigate the left-direction score shift, and measure
  collection improvements only if simulation limits end-to-end throughput.

## Go2 readiness

- **Physical operator path:** `OperatorModeArbiter.hh` and the F710 replay are implemented;
  `config/robots/unitree_go2/overrides.toml` disables `[operator_input]`. Do not enable ground
  motion by setting an initial locomotion mode: check precedence and all legal transitions on
  the intended hardware input first. The supervisor's operator gate passes `allow_rl=false`
  and `OperatorSnapshotInput.cc` requests only the MPC gait. Joint-PD deployment exists through
  its separate path; residual-WBC deployment is rejected in `MdlRLPolicy.cc`. Validate the
  actual selected model/manifest, engage ramp and measured estimator/observation parity.
- **Real firmware / transport:** Verify service release, CRC and motor-mode acceptance, real
  sign mapping and limits, firmware remote stop and stream-loss behavior under restraint.
  Loopback has no motion service or firmware command-loss watchdog and ignores frame checks.
  `go2bench listen` initializes the driver, including damping and configured service release;
  it is not a receive-only hardware probe.
- **Latch recovery and remote failures:** `MdlUnitreeDriver` latches fresh→stale and can
  resubscribe, but the current harness tests plant disappearance, not restoration with a latch
  still set. The driver clear method is not wired to the operator arbiter. Test lost, restored,
  frozen and out-of-order input; SDK remote freshness cannot detect a transmitter repeating
  its last nonzero frame. Do not rely on a reconnected stream or software restart for safe
  motion. The operator acceptance test exercises the simulated input transport only.
- **Real-time, monitoring and limits:** Verify actual rig CPU affinity, RT permission,
  memory locking, state age and ~500 Hz command rate before active behavior. Loopback on a
  non-RT dev host measured about 430 Hz without tripping the >3 ms streak watchdog. The
  stall watchdog sends damping only while its process is alive. Verify the full stop sequence
  in controlled conditions, including process loss; nonzero fatal exit status does not make
  a fatal exit a controlled damping shutdown. Verify thermal, current and battery monitoring
  and real friction/gains; the driver checks battery only at startup (SoC zero is skipped),
  and the pitch/roll/height safety module does not implement joint/temperature trips.
- **Fall detection may not arm:** `MdlGo2Safety` arms only after the robot was upright for about
  0.5 s. With a NaN in the state estimate during stand-up it never does, so the driver's damping is
  the only protection. In loopback stage 5 (policy) it did not arm in most runs either, before and
  after the controller change; the cause is not known yet. Settle both before a policy runs on the
  robot.

## Training and environments

- **TRUBA startup:** ~60 s between trainer entry and manifest write in jobs 7151511 and 7152317
  vs ~4 s in 7150719 (TensorBoard event and manifest mtimes in the scratch speed runs).
  The git-provenance step is implicated; the cause is unknown.
- **Command RNG independent of trainer seed:** `[rl_command_source] policy_random_seed = -1`
  in `envpool.toml` causes `MdlRLCommandSource` to seed from `std::random_device`.
  Pin that TOML key when exercising reproducibility.
- **Long-run logging crash:** with LogServer enabled a process segfaults in its listener
  after 370–630 resets; 600 resets with logging disabled pass (see
  `data/bughunt/sonnet/06_runtime_lifecycle.md`). Current training disables it. Retest
  against the pinned rtrobot before enabling logging in long serial runs.
- **Multiple envs in one process:** a v0 create/close/create test killed the process without
  a diagnostic; one process per env worked. Later `src/training/tests/test_terrain.py`
  makes/closes five WBC envs in one process. Reproduce under controlled logging settings
  before treating this as a general EnvPool lifecycle failure.
- **Spawn jitter:** on flat ground with `pi_01_0100`, `wbc_init_pos_jitter = 1.0` m caused
  16/32 falls within 4 s versus 0/32 at 0.3 m (`data/tmp/bumps_261217/`). Cause unknown.
- **PD reset:** `QuadrupedPDEnv::Reset` sets randomized state but does not step the
  module-level estimator before the first observation; it can report nominal pose/velocity.
  Code inspection, not a measured effect.
- **Collection throughput:** EnvPool with policy but without SB3 cost 12.6 s per round vs
  15.7 s through SB3 on TRUBA; the `VecAdapter.step_wait` per-env loop is a suspect.
  Learning takes about as long as simulation in overlap mode. Async EnvPool stepping
  improved isolated simulation to ~11.1 s but needs a custom collector; defer until the
  collector is the bottleneck.

- **No self-contact on the GPU:** the GPU robot touches only the floor, so its policies learn recovery
  steps in which the legs hit each other in the CPU simulator. `261231_gpufull_s1` survives 65 and 78 of
  100 left and right kicks of 3 m/s there, and 99 and 100 with self-contact switched off;
  `261231_gpufull_s0` at 70 M steps 63 and 100 (left), `pi_02_0200` 81 and 94 (left). The 11 flat-ground
  policies of families 00 and 01 and Epsilon s0, trained with self-contact, survive 93-100 in their own
  code. In up and down kicks self-contact changes nothing. Speed of the GPU environment on a V100 with
  4,096 robots: 167,000 steps/s now, 120,000 with every real mesh against the floor, 112,000 with
  self-contact too (`nconmax=48`, `njmax=192`). To do: switch it on and retrain.
- **Upward kicks, policies trained on the GPU:** 44-62 of 100 survive 3 m/s, against 82-96 for the same
  11 policies and 26-76 for family 02. Shapes and self-contact do not explain it. One known difference:
  before c0f3393 the ramp reached 3 m/s at 2.2 M steps instead of 24.3 M. Not tested yet: a GPU run with
  the early ramp (`--ramp-steps 7500000`).

## Controller and estimator

- **Cutoff weight:** `updateForceObserver` gives the new observer term weight
  `exp(-freq * dt)`, so increasing `contact_consistent_cut_off_freq` increases smoothing.
  At 500 rad/s and 2 ms, effective time constant is about 4.4 ms, rather than 2 ms.
  A fix changes inputs to policies trained with estimated forces; remeasure and retrain.
- **Invalid reading stays in the state filter:** after one NaN sensor value the base filter keeps
  the NaN until the next reset. The motors get zero commands from then on (the Go2 driver damps
  them), so the robot sinks down until the program restarts. The filter before it did the same.
  Skipping the filter update for such a tick would fix it.
- **Tiny physics step:** `MdlSimDriver::_integrate` can take a near-zero remainder step
  after two nominal 1 ms physics updates in a 2 ms tick. The recorded run averaged 2.25
  steps/tick (`data/bughunt/sonnet/05_sim_driver.md`). Confirm with a physics-step count.
- **MPC heading:** `ConvexMPCLocomotion.cpp` gives WBIC a zero desired yaw even when
  the MPC reference starts at measured heading. This can oppose a turn command.
  Code inspection; the forward push grid does not exercise it. The WBC policy supplies
  measured heading through its own locomotion-state module.
- **Joint-limit forces and late swing targets:** the Epsilon seeds ride the HR knee near
  its limit for 94–98% of measured stance; the estimator lacks the resulting limit
  torque. Recorded force bias is ~100 N. The mirrored-policy test moves the limp to HL.
  The WBC knee barrier and reward reduce limit use but do not model active-limit torque.
  `pi_00_0100` also moves swing targets 6–12 cm in the last ~45 ms, with 3–12 cm landing
  errors vs within 2 cm with offsets zeroed. Evidence: `data/estimator_obs_pilot/` and
  `data/limitfix/`.
- **Contact geometry and kicks:** `footContactState` measures foot spheres (the PD
  air-time reward uses it); the WBC observation sums the bodies that also carry calf
  mesh load. Pilot sphere-only forces total ~38% of body weight during walking. The
  estimated point differs from the calf-hull contact; measured vertical estimates are
  1–10% low and kick-onset contact error is ~22% vs 9.6% overall
  (`data/estimator_obs_pilot/`). Check geometry, force cutoff and contact switches when
  treating these signals as training labels.

## Paper and estimator

- **Curriculum provenance:** intended 2/3 m/s transitions are 8.1/24.3 M policy steps.
  The earlier physics-step counter advanced about 11.25× as fast (about 0.7/2.2 M for
  the recorded pre-fix policies through `pi_01_0800`). Evidence:
  `data/bughunt/sonnet/05_sim_driver.md`. The current driver uses simulated time across
  resets (`MdlSimDriver::_advanceExternalForceRamp`); do not describe old artifacts as trained on
  the current effective schedule.
- **Cross-build Epsilon:** for the n=100, 60-cell velocity sweep with eval seed 100,
  recorded s0 score 77.43% vs 76.33% on the MuJoCo 3.11/Bazel stack, left 81.9→70.4%
  and left c50 4.25→3.67 m/s. A matched-build seed-0 retrain scores 76.98%
  (left 76.1%). See `data/evaluation/results/261208_full_eps_s0` and
  `data/261208_epsrepro_pfix_s0/`. Cause not isolated.
- **Uneven ground:** on 12 cm bumps with pushes, 12.5% of robots fall with the per-leg estimate and
  18.6% with the gait schedule only. The schedule policy with more exploration noise reaches 12.1%
  (`pi_02_0101`), so the noise settings matter as much as the estimate. One training seed each; see
  the [catalog](policies.md).
- **Obstacle course, `course-check` still best:** with the learning rate and the action noise annealed and a
  privileged critic (`261229_course-fix_s0`, `261230_course-fix_s1`), policies no longer lose the 15 cm stairs
  late in training: 71% and 90% across at 30 M steps, against 33% and 46% for `261226_course-edges_s0` and
  `261229_course-edges_s1`. They fall on the way down instead (34% of descents, 8% for `course-check`). With
  0.8 s of history (`261230_course-hist_s0`, `_s1`) that is 12%, but 28% with pushes. On the exam courses
  without pushes `261226_course-check_s0` with the reflex crosses 48%, the new runs 30 to 39%. It is one seed,
  trained on slanted edges and without the reflex; which of these matters is not known. Every policy falls on
  30 to 50% of the block fields. Evidence: the runs' `RUN.md`.
- **Protocol and nominal metrics:** finalize the seed allocation, completed checkpoints,
  matched nominal commands/durations and parity criterion described in the
  [paper protocol](paper.md). Official Rudin `.pt` artifacts are limited
  to vectorized survival in `evaluation/core/_rl_eval.py`; the traced journal campaign
  needs their effort and tracking channels, or an explicitly qualified comparison.

## Missing evidence

If a proof path is absent in your checkout, use the checked-in source named in the entry
and reproduce the measurement before drawing conclusions. Keep run logs under `data/`.
