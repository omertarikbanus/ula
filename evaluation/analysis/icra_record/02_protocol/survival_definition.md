# Survival: the definition, verbatim

Every headline number in this record is a survival rate. The definition is
therefore the load-bearing methodological choice, and a paper must state it
exactly.

Implemented in `evaluations/core/metrics.py:205-228`. Tagged
`scoring_version = "phase_window_v2"` in every result's provenance
(`core/runner.py:328`).

## Constants

```python
Z_MIN, Z_MAX = 0.20, 0.75      # m — healthy body-height band
T_EVAL       = 5.5             # s — post-onset scoring window
WINDOW_TOL   = 0.05            # s — one control step of slack
```

## Rule

Let `t0` be the push onset time. Take every logged row with
`t0 <= t <= t0 + 5.5`. Then:

```
survived = 1  iff  Z_MIN <= z <= Z_MAX  for every row in the window
                   AND  t_last >= t0 + T_EVAL - WINDOW_TOL
```

Three consequences a reader must understand:

1. **It is a geometric condition on base height alone.** Not on reward, not on
   orientation, not on tracking error, not on remaining upright in any
   attitude sense. A robot that ends the window inverted but with its base
   between 0.20 m and 0.75 m scores as survived. See `03_results/failure_shape/`
   for the measurement establishing that this does not actually happen at a
   meaningful rate.

2. **It is one-strike.** A single row outside the band anywhere in the 5.5 s
   window fails the episode, even if the robot recovers immediately afterward.
   The failure-shape experiment quantifies how often this occurs: ~7% of
   episodes (7 of 96) dipped out and recovered.

3. **A truncated log cannot survive.** If the log ends before
   `t0 + 5.45`, the episode is scored as a failure regardless of the height it
   held. This is why `terminate_when_unhealthy` interacts with scoring — see
   `comparability.md`.

If the robot falls before onset, the window is empty and the episode is scored
as an immediate failure, not as missing data.

## Applied identically to every controller

The same function scores the baseline and the learned policies. The upper
bound `Z_MAX = 0.75` is not vestigial: an upward push can drive the base above
it, and that scores as a failure for either controller.

## A second rule, measured — and the band's two failure modes

The Rudin arm additionally carries legged_gym's own fall rule (base contact,
`|pitch| > 1.0`, `|roll| > 0.8`) per episode, evaluated over the same full
window. Having two rules on one set of episodes exposes both ways this band can
be wrong, and they pull in opposite directions:

- **It can call a dip a fall.** That arm walks at 0.207 m, 7 mm above `Z_MIN`,
  so a shallow crouch fails the episode with the robot upright and walking. At
  left 10 N·s the band scores 81/128 where the fall rule scores 128/128.
- **It can miss a real fall.** `Z_MIN ≤ z ≤ Z_MAX` says nothing about attitude,
  as stated above. At up 58 N·s the band scores 79/128 and the fall rule 2/128 —
  the robot is tipping with its base still inside the band.

`03_results/failure_shape/` establishes that neither failure mode occurs at a
meaningful rate **for the residual arms** (7% recover after an excursion; 45 of
55 failures end past 40°). That measurement was made on those arms and does not
transfer to an arm whose stance height differs by 10 cm. Where a controller's
nominal height sits near a band edge, report both rules or report the height.

The band remains the primary rule for every arm in this record, because changing
it would invalidate the measurements it already scored. A paper must state it
exactly, and state that the second arm's upward result is rule-sensitive.

## What "J50" means

**J50 is the impulse at which the survival rate crosses 50%**, obtained by
linear interpolation between the two ladder rungs that bracket the first
downward crossing. It is a derived summary, not a measured quantity.

Two cautions, both of which bit during this study:

- **J50 is undefined when the curve is non-monotone.** The baseline's upward
  curve rises significantly between 43 and 47 N·s, so its "J50" is merely the
  first crossing and should not be quoted as a scalar. See
  `04_findings/claims.md`, claim N4.
- **J50 is blind to the tail.** Two controllers can have identical J50 while
  one survives a quarter of episodes at an impulse the other never survives.
  This is exactly what happens in the forward direction and is the study's
  most important single result. Reporting J50 alone would have concealed it.
  Report the curve.
