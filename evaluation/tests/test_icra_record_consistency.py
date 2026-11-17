"""Guard numerical claims and active environment defaults against drift."""

import csv
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]          # ula/ monorepo root
RECORD = REPO / "evaluation" / "analysis" / "icra_record"
TRAINING = REPO / "src" / "training"
# registration.py is part of the envpool patch overlay: needs `make setup`.
ENVPOOL_GYM = REPO / "third-party" / "envpool" / "envpool" / "mujoco" / "gym"


def test_ladder_transition_arithmetic_is_six_by_seven():
    directions = 6
    rungs = 7
    assert directions * (rungs - 1) == 36
    claims = (RECORD / "04_findings" / "claims.md").read_text()
    results = (RECORD / "03_results" / "j50_ladder" / "README.md").read_text()
    assert "all 36 adjacent-rung transitions per controller" in claims
    assert "of 24" not in results


def test_tail_test_count_matches_the_archived_table():
    with (RECORD / "data" / "tail_tests.csv").open(
            newline="") as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    assert count == 10
    statistics = (RECORD / "02_protocol" / "statistics.md").read_text()
    assert "analysis performs 10 Fisher tests" in statistics
    assert "performs 20" not in statistics


def test_record_does_not_claim_identical_controller_prepush_states():
    for relative in ("02_protocol/statistics.md", "02_protocol/push_injection.md"):
        assert "same pre-push state" not in (RECORD / relative).read_text()


def test_gamma_v0_is_default_but_v1_registration_is_retained():
    train = (TRAINING / "train.py").read_text()
    evaluate = (TRAINING / "eval.py").read_text()
    harness = (REPO / "evaluation" / "core" / "_rl_eval.py").read_text()
    registration = (ENVPOOL_GYM / "registration.py").read_text()
    assert 'default="QuadrupedPD-v1" if unitree else "QuadrupedWBC-v0"' in train
    assert 'default="QuadrupedWBC-v0"' in evaluate
    assert 'DEFAULT_ENV_NAME = "QuadrupedWBC-v0"' in harness
    assert '("v1", True)' in registration


def test_record_generator_asserts_its_declared_counts():
    script = (RECORD / "scripts" / "gen_results.py").read_text()
    assert "RUNGS_PER_DIRECTION = 7" in script
    assert "TRANSITIONS_PER_CONTROLLER == 36" in script
    assert "EXPECTED_TAIL_TESTS = 10" in script
    assert "monotonicity_tests" in script


def test_robustness_matrix_contains_only_supported_matched_scenarios():
    matrix = (REPO / "evaluation" / "tests" / "robustness.py").read_text()
    assert '"low_friction"' in matrix
    assert '"sensor_x2"' in matrix
    assert '"impulse_short"' in matrix
    assert "terrain excluded" in matrix
