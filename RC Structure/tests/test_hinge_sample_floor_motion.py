"""Floor velocity and acceleration in the hinge samples (2026-11-17).

The analysis returns the velocity and acceleration of every floor master at every step; the sample keeps them on the
0.02 s clock as floor_vel_in_s and floor_acc_in_s2, on the same rows as floor_disp_in, relative to the ground.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "Data_Generation"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import Hinge_Sample as hs  # noqa: E402


class FloorHistoryOnClockTest(unittest.TestCase):
    def setUp(self):
        self.step = hs.CLOCK_DT / 4.0                       # four analysis steps per clock step
        self.time = np.arange(0, 41) * self.step            # row 0 is the gravity state
        rows = len(self.time) - 1
        # two floors, floor1_x, floor1_y, floor2_x, floor2_y; every column a different known function of the row
        self.history = np.stack([np.arange(1, rows + 1) * scale for scale in (1.0, -2.0, 10.0, 0.5)], axis=1)

    def test_rows_and_layout(self):
        out = hs.floor_history_on_clock(self.time, self.history)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (11, 2, 2))             # 0.2 s on the 0.02 s clock, 2 floors, X and Y
        self.assertTrue(np.isnan(out[0]).all())             # no building response for the gravity state
        # clock row k is analysis row 4 k, whose value is 4 k times the column's scale
        for k in range(1, 11):
            np.testing.assert_allclose(out[k], np.array([[4 * k * 1.0, 4 * k * -2.0], [4 * k * 10.0, 4 * k * 0.5]]),
                                       rtol=1e-6)

    def test_same_rows_as_the_displacement(self):
        shear = np.zeros((len(self.time) - 1, 2))
        disp, _shear = hs.building_response_on_clock(self.time, self.history, shear)
        out = hs.floor_history_on_clock(self.time, self.history)
        np.testing.assert_array_equal(out[1:], disp[1:, :, :2])
        self.assertEqual(len(out), len(disp))

    def test_refuses_a_history_of_the_wrong_shape(self):
        for bad in (self.history[:-1], self.history[:, :3], self.history.ravel()):
            with self.assertRaises(hs.SampleError):
                hs.floor_history_on_clock(self.time, bad)

    def test_optional_arrays_are_named(self):
        for name in ("floor_vel_in_s", "floor_acc_in_s2"):
            self.assertIn(name, hs.OPTIONAL_RUN_ARRAYS)
            self.assertIn("relative to the ground", hs.OPTIONAL_RUN_ARRAYS[name])


if __name__ == "__main__":
    unittest.main()
