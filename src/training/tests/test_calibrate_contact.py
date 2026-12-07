"""Unit tests for contact hysteresis replay in calibrate_contact.py."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from calibrate_contact import replay_contact


def _forces_from_fz(fz):
    """Pack per-leg F_z (T, E, 4) into (T, E, 12) with decoy Fx/Fy values."""
    arr = np.full(fz.shape[:-1] + (12,), 999.0, dtype=np.float64)
    arr[..., 2::3] = fz
    return arr


class ReplayContactTests(unittest.TestCase):
    def test_on_off_hysteresis_and_strict_boundaries(self):
        fz = np.zeros((7, 1, 4), dtype=np.float64)
        # Strict > on (35), hold in [20, 35], strict < off (20).
        fz[:, 0, 0] = [35.0, 35.1, 35.0, 20.0, 19.9, 25.0, 35.1]
        starts = np.zeros((7, 1), dtype=bool)
        starts[0, 0] = True

        out = replay_contact(_forces_from_fz(fz), starts, on_n=35.0, off_n=20.0)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out[:, 0, 0], [0, 1, 1, 1, 0, 0, 1])
        np.testing.assert_array_equal(out[:, 0, 1:], 0.0)

    def test_episode_start_resets_before_applying_row_force(self):
        fz = np.zeros((4, 2, 4), dtype=np.float64)
        fz[:, 0, 0] = [40.0, 25.0, 25.0, 40.0]
        fz[:, 1, 0] = [40.0, 25.0, 25.0, 10.0]
        starts = np.array([
            [True, True],
            [False, False],
            [True, False],   # env 0 resets in hysteresis band -> 0; env 1 stays 1
            [True, False],   # env 0 resets then 40 > 35 -> 1; env 1 drops < 20 -> 0
        ])

        out = replay_contact(_forces_from_fz(fz), starts, on_n=35.0, off_n=20.0)
        np.testing.assert_array_equal(out[:, 0, 0], [1, 1, 0, 1])
        np.testing.assert_array_equal(out[:, 1, 0], [1, 1, 1, 0])

    def test_float32_thresholds_match_cpp(self):
        # In float64, float32(35.2) > 35.2 and float32(35.1) < 35.1; in float32
        # both are exact ties and must not trigger strict > / <.
        on_val, off_val = 35.2, 35.1
        self.assertGreater(float(np.float32(on_val)), on_val)
        self.assertLess(float(np.float32(off_val)), off_val)

        fz = np.zeros((3, 1, 4), dtype=np.float64)
        fz[:, 0, 0] = [float(np.float32(on_val)), 50.0, float(np.float32(off_val))]
        starts = np.array([[True], [False], [False]])

        out = replay_contact(_forces_from_fz(fz), starts, on_n=on_val, off_n=off_val)
        np.testing.assert_array_equal(out[:, 0, 0], [0, 1, 1])

    def test_rejects_off_above_on(self):
        fz = np.zeros((1, 1, 4), dtype=np.float64)
        starts = np.array([[True]])
        with self.assertRaises(ValueError):
            replay_contact(_forces_from_fz(fz), starts, on_n=20.0, off_n=35.0)


if __name__ == "__main__":
    unittest.main()
