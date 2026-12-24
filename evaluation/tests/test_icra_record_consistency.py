"""Guard active environment defaults and the robustness matrix against drift."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]          # ula/ monorepo root
TRAINING = REPO / "src" / "training"
ENVPOOL_GYM = REPO / "src" / "rl_env" / "ula_envs"   # registration.py


def test_gamma_v0_is_default_but_v1_registration_is_retained():
    train = (TRAINING / "train.py").read_text()
    evaluate = (TRAINING / "eval.py").read_text()
    harness = (REPO / "evaluation" / "core" / "_rl_eval.py").read_text()
    registration = (ENVPOOL_GYM / "registration.py").read_text()
    assert 'default="QuadrupedPD-v1" if unitree else "QuadrupedWBC-v0"' in train
    assert 'default="QuadrupedWBC-v0"' in evaluate
    assert 'DEFAULT_ENV_NAME = "QuadrupedWBC-v0"' in harness
    assert '("v1", True, False)' in registration


def test_robustness_matrix_contains_only_supported_matched_scenarios():
    matrix = (REPO / "evaluation" / "tests" / "robustness.py").read_text()
    assert '"low_friction"' in matrix
    assert '"sensor_x2"' in matrix
    assert '"impulse_short"' in matrix
    assert "terrain excluded" in matrix
