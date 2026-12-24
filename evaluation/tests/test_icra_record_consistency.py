"""Guard active environment defaults and the robustness matrix against drift."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]          # ula/ monorepo root
TRAINING = REPO / "src" / "training"


def test_v0_is_the_default_env():
    train = (TRAINING / "train.py").read_text()
    harness = (REPO / "evaluation" / "core" / "_rl_eval.py").read_text()
    assert 'default="QuadrupedWBC-v0"' in train
    assert 'DEFAULT_ENV_NAME = "QuadrupedWBC-v0"' in harness


def test_robustness_matrix_contains_only_supported_matched_scenarios():
    matrix = (REPO / "evaluation" / "tests" / "robustness.py").read_text()
    assert '"low_friction"' in matrix
    assert '"sensor_x2"' in matrix
    assert '"impulse_short"' in matrix
    assert "terrain excluded" in matrix
