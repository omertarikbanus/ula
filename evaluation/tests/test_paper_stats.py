import pytest

from evaluation.core import paper_stats as S


def test_auc_is_normalized_and_uses_the_full_curve():
    assert S.survival_auc([(0, 1), (2, 0.5), (4, 0)]) == pytest.approx(0.5)
    assert S.survival_auc([(0, 1), (2, 0.75), (4, 0)], lower=0, upper=4) \
        == pytest.approx(0.625)


def test_holm_adjustment_is_monotone_in_sorted_order():
    assert S.holm_adjust([0.0064, 1e-10, 0.02]) == pytest.approx(
        [0.0128, 3e-10, 0.02])


def test_hierarchical_bootstrap_uses_seed_and_scenario_identifiers():
    rows = []
    for method, offset in (("baseline", 0.0), ("treatment", 0.2)):
        for train_seed in (1, 2, 3):
            for scenario in ("a", "b", "c"):
                rows.append({"method": method, "train_seed": train_seed,
                             "scenario_id": scenario, "value": offset + train_seed})
    result = S.hierarchical_bootstrap_difference(
        rows, "treatment", "baseline", draws=100, seed=7)
    assert result["ci_low"] <= result["estimate"] <= result["ci_high"]
    assert len(result["bootstrap_samples"]) == 100
