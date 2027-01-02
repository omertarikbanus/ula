# Open issues

What is still to do, and the known problems with their evidence. Add an entry with its proof when
you find something, and remove it when it is fixed. Paths under `data/` are local results that are
not part of the repository.

## Todo

- [ ] Close the Go2 readiness gates below before physical motion.
- [ ] Handle active joint limits in the force estimator.
- [ ] Recollect Kim and Rudin on the current code and settle the remaining choices of the
  [paper protocol](paper.md#still-undecided). The heading of the MPC gait follows the turn command now, and
  the joint-PD task has a right first observation and noise that differs between seeds, so do not mix new
  cells with old ones.
- [ ] Validate the 3-seed GPU family `04` force-sensing results (`pi_04_41xx`–`44xx`) on CPU bumps
  and/or with more seeds if higher statistical power is needed for the paper. On 3 H100 seeds,
  `est_leg` and `est_foot,est_body + estimate` beat no-force on kicks (88.8–89.8 % vs 86.8 % CPU,
  down 4 m/s 60–62 % vs 41 %) and 12 cm GPU bumps (10.6–11.0 % vs 11.9 %), with seed spread
  ~1.3–2.5 pp; `true_foot` scores worse on GPU bumps because Warp 3.11 height-field contacts spike.
- [ ] Find the cause of the log-server crash after several hundred resets (in `rtrobot`).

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
- **Latch recovery and remote failures:** loopback shows that a lost stream stops the robot and that
  one that comes back does not start it again. The driver clear method is not wired to the operator
  arbiter, so only a restart clears the latch. Not tested: repeated and out-of-order frames; the driver
  takes a repeated old frame for a fresh one. SDK remote freshness cannot detect a transmitter
  repeating its last nonzero frame. `MdlUnitreeDriver::decodeSnapshotLocked_()` does not check
  finiteness on decoded `wireless_remote` stick floats (`±inf` stalls `MdlRLPolicy::wrapToPi()`
  until the 20 ms overrun monitor damps; `NaN` latches heading/velocity filters). With
  `release_motion_service = false`, a narrow startup race in `MdlUnitreeDriver::update()` between
  `stateAgeUs()` and `_state_ever_received` can fail safe by latching `kEstopStateStale` on the
  first frame. The operator acceptance test exercises the simulated input transport only.
- **Real-time, monitoring and limits:** Verify actual rig CPU affinity, RT permission,
  memory locking, state age and ~500 Hz command rate before active behavior. Loopback on a
  non-RT dev host measured about 430 Hz without tripping the >3 ms streak watchdog. The
  stall watchdog sends damping only while its process is alive. Verify the full stop sequence
  in controlled conditions, including process loss; nonzero fatal exit status does not make
  a fatal exit a controlled damping shutdown. Verify thermal, current and battery monitoring
  and real friction/gains; the driver checks battery only at startup (SoC zero is skipped),
  and the pitch/roll/height safety module does not implement joint/temperature trips.
- **Limits and foot trust of the deployed policy:** its fall limit, 0.10 m of trunk height over the
  lowest foot, and the 0.12 m that arm the detection come from loopback only; measure the policy's leg
  height on the robot first. The state filter trusts the policy's feet only with
  `contact_observer_enable`, which is on in the loopback profile and off for the robot: compare
  `contact_prob` with real contacts, then switch it on, or the policy's speed input drifts. In loopback a
  rear foot slips under load, which makes that input 0.07 m/s too high.

## Training and environments

- **Long-run logging crash:** with LogServer enabled a process segfaults in its listener
  after 310–630 resets; 1,000 resets with logging disabled pass (see
  `data/bughunt/sonnet/06_runtime_lifecycle.md`). Training disables it. The cause is in `rtrobot`.
- **Bumps of 16 cm are harder on the GPU:** with kicks, 43-56 % of the robots fall within 10 s there with
  the four policies of family 02, against 29-40 % in the CPU environment; on flat ground and 12 cm bumps they
  agree. MuJoCo Warp 3.11 gives some contacts with a height field a false depth, which also spikes
  `true_foot` forces so `pi_04_44xx` (`true_foot` + `truth`) falls more on GPU bumps than estimated-force
  policies (`pi_04_42xx`, `pi_04_43xx`).
- **Hard downward kicks on flat-ground 32-step GPU runs:** flat-ground GPU runs with 32-step rounds
  (`261231_gpuflight_leg_s0/s1`, `body_s0`) survive 2–6 % of 4 m/s straight-down kicks in CPU MuJoCo
  against 30 % for the matched CPU run (`261231_cpuflight_leg_s0`) and 20–55 % for older CPU policies
  (the other 11 kicks match, 92–93 %). Longer rounds on bumps (`--n-steps 64 --std-max 0.50 --ent-coef 0.01`,
  family `04`) lift 4 m/s downward survival to 57–76 % for force-sensing policies (and 86–100 % at 3 m/s).

## Controller and estimator

- **Joint-limit forces and late swing targets:** the Epsilon seeds ride the HR knee near
  its limit for 94–98% of measured stance; the estimator lacks the resulting limit
  torque. Recorded force bias is ~100 N. The mirrored-policy test moves the limp to HL.
  The WBC knee barrier and reward reduce limit use but do not model active-limit torque.
  `pi_00_0100` also moves swing targets 6–12 cm in the last ~45 ms, with 3–12 cm landing
  errors vs within 2 cm with offsets zeroed. Evidence: `data/estimator_obs_pilot/` and
  `data/limitfix/`.
- **Contact geometry and kicks:** `footContactState` measures foot spheres (the PD
  air-time reward uses it); the WBC observation sums the bodies that also carry calf
  mesh load, so the reward sees only 42 % of the feet that carry load; a fix changes the recipe of
  the PD baseline. Pilot sphere-only forces total ~38% of body weight during walking. The
  estimated point differs from the calf-hull contact; measured vertical estimates are
  1–10% low and kick-onset contact error is ~22% vs 9.6% overall
  (`data/estimator_obs_pilot/`). Check geometry, force cutoff and contact switches when
  treating these signals as training labels.

## Obstacle course

- **Blocks of 17 to 20 cm:** the best blind policy, `270102_parkour_sym200_s0` (symmetric, GPU, 200 M steps),
  crosses 92.2 +- 0.7% of 512 courses in MuJoCo that no choice between policies has seen; the best CPU policy,
  `261226_course-check_s0` with the reflex, 39% of the exam's. It fails on nothing but the blocks. Another 200 M
  steps gain nothing (`270102_parkour_sym400_s0`, +0.2 +- 0.8 points on 2,048 courses), and the two policies fall
  on different courses, 12 in common of 161 and 157, as many as by chance: what is left looks like bad luck with
  single steps. A front foot that swings towards a step of 18 cm or more and is stopped by its face is the usual
  start of a fall. No constant change of lift, trunk height, speed or gait helps, nor does letting go of the wall
  or stepping higher after it. Not decided: history (`270102_parkour_hist_s0`) and seeing the true ground
  (`270102_parkour_oracle_s0`) gained nothing at 85 M steps, but without the symmetric policy, and the second was
  badly trained: it also fell on rough ground and stairs. Learning from mirror images instead of a symmetric policy
  collapsed at 200 M steps (`270102_parkour_longmirror_s0`). Evidence: the runs' `RUN.md`.

## Missing evidence

If a proof path is absent in your checkout, use the checked-in source named in the entry
and reproduce the measurement before drawing conclusions. Keep run logs under `data/`.
