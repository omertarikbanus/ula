"""Paper-level estimands and multiplicity-aware inference helpers.

These routines intentionally consume plain records so the later data/plot
pipeline can use them without imposing a dataframe dependency.  A record must
identify the training seed and disturbance scenario separately: episodes are
not independent policy samples.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict


def survival_auc(points, lower=None, upper=None):
    """Normalized trapezoidal area under a survival-vs-impulse curve.

    ``points`` is an iterable of ``(impulse_Ns, survival_probability)``.  The
    result is in [0, 1] for valid probabilities and is the primary directional
    robustness estimand; it remains well-defined for non-monotone curves.
    """
    ordered = sorted((float(x), float(y)) for x, y in points)
    if len(ordered) < 2:
        raise ValueError("AUC needs at least two impulse rungs")
    if len({x for x, _ in ordered}) != len(ordered):
        raise ValueError("impulse rungs must be unique")
    if any(not 0.0 <= y <= 1.0 for _, y in ordered):
        raise ValueError("survival probabilities must lie in [0, 1]")
    lo = ordered[0][0] if lower is None else float(lower)
    hi = ordered[-1][0] if upper is None else float(upper)
    if not lo < hi or lo < ordered[0][0] or hi > ordered[-1][0]:
        raise ValueError("normalization bounds must lie within the measured curve")
    clipped = [(x, y) for x, y in ordered if lo <= x <= hi]
    area = sum((right[0] - left[0]) * (left[1] + right[1]) / 2.0
               for left, right in zip(clipped, clipped[1:]))
    return area / (hi - lo)


def holm_adjust(p_values):
    """Holm-adjust p-values in input order; rejects invalid p-values."""
    values = [float(value) for value in p_values]
    if any(not 0.0 <= value <= 1.0 or not math.isfinite(value) for value in values):
        raise ValueError("p-values must be finite values in [0, 1]")
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    adjusted = [0.0] * len(values)
    running = 0.0
    count = len(values)
    for rank, (index, value) in enumerate(indexed):
        running = max(running, (count - rank) * value)
        adjusted[index] = min(1.0, running)
    return adjusted


def hierarchical_bootstrap_difference(records, treatment, baseline, *,
                                      draws=10_000, seed=0,
                                      value_key="value"):
    """Bootstrap treatment-minus-baseline with seed and scenario resampling.

    Every record needs ``method``, ``train_seed``, ``scenario_id``, and
    ``value_key``. The outer level resamples the common training-seed labels.
    For every selected seed, the inner level resamples its common scenario IDs
    jointly across the two methods. This preserves the designed common
    disturbance schedule while avoiding the invalid fiction that all episodes
    are independent policies.
    """
    if draws < 1:
        raise ValueError("draws must be positive")
    by_method = defaultdict(lambda: defaultdict(dict))
    for row in records:
        method, train_seed, scenario = (row["method"], row["train_seed"],
                                        row["scenario_id"])
        value = float(row[value_key])
        if not math.isfinite(value):
            raise ValueError("bootstrap values must be finite")
        if scenario in by_method[method][train_seed]:
            raise ValueError("duplicate method/seed/scenario record")
        by_method[method][train_seed][scenario] = value
    if not by_method[treatment] or not by_method[baseline]:
        raise ValueError("both methods require at least one training seed")

    rng = random.Random(seed)
    seeds = sorted(set(by_method[treatment]) & set(by_method[baseline]))
    if not seeds:
        raise ValueError("methods have no shared training-seed labels")

    def sampled_difference():
        per_seed = []
        for sampled_seed in (rng.choice(seeds) for _ in seeds):
            scenarios = sorted(set(by_method[treatment][sampled_seed]) &
                               set(by_method[baseline][sampled_seed]))
            if not scenarios:
                raise ValueError("a shared training seed has no shared scenarios")
            per_seed.append(sum(
                by_method[treatment][sampled_seed][scenario] -
                by_method[baseline][sampled_seed][scenario]
                for scenario in (rng.choice(scenarios) for _ in scenarios)
            ) / len(scenarios))
        return sum(per_seed) / len(per_seed)

    samples = [sampled_difference() for _ in range(draws)]
    samples.sort()
    lo = samples[int(0.025 * (draws - 1))]
    hi = samples[int(0.975 * (draws - 1))]
    return {"estimate": sum(samples) / draws, "ci_low": lo, "ci_high": hi,
            "draws": draws, "bootstrap_samples": samples}
