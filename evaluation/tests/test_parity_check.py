from evaluation import parity_check


def test_parse_ignores_unrelated_output():
    text = "\n".join([
        "** Entering main loop...",
        "PARITY max_torque=23.700 23.700 45.430",
        "PARITY contact_mu=0.450",
        "some other log line",
    ])
    assert parity_check.parse_parity_lines(text) == {
        "max_torque": "23.700 23.700 45.430",
        "contact_mu": "0.450",
    }


def test_compare_reports_every_shared_mismatch():
    baseline = {"contact_mu": "0.450", "body_height": "0.320", "step_period_us": "2000"}
    proposed = {"contact_mu": "0.450", "body_height": "0.360", "step_period_us": "1000"}
    problems = parity_check.compare(baseline, proposed)
    assert len(problems) == 2
    assert any("body_height" in p for p in problems)
    assert any("step_period_us" in p for p in problems)


def test_compare_is_silent_when_in_parity():
    same = {"contact_mu": "0.450", "body_height": "0.320"}
    assert parity_check.compare(same, dict(same)) == []


def test_compare_flags_a_missing_key():
    problems = parity_check.compare({"contact_mu": "0.450"}, {})
    assert len(problems) == 1
    assert "contact_mu" in problems[0]


def test_separable_keys_never_fail():
    baseline = {"contact_mu": "0.450", "floating_base_weight": "50.000"}
    proposed = {"contact_mu": "0.450", "floating_base_weight": "10.000"}
    assert parity_check.compare(baseline, proposed) == []
