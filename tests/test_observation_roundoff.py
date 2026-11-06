"""Regression checks for normalized mass floating-point boundaries."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weighing"))
from ratio_observation import RatioObservationBuilder, validate_observation


class ObservationRoundoffTests(unittest.TestCase):
    def observation(self):
        x = np.zeros(23, dtype=np.float32)
        x[1] = .5
        x[-1] = .2
        x[6:22] = np.arange(16) - 8  # Latent values must remain unbounded.
        return x

    def test_full_charge_float32(self):
        m = (4 / 3) * math.pi * .00015**3 * 2000
        x = self.observation()
        x[0] = (np.float32(1560) * np.float32(m * 50)) / np.float32(1560 * m * 50)
        self.assertGreater(float(x[0]), 1.)
        before = x.copy()
        y = validate_observation(x)
        self.assertEqual(float(y[0]), float(before[0]))
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(y[7:], before[7:])

    def test_signed_mass_change_and_batch(self):
        x = np.stack([self.observation(), self.observation()])
        x[:, 0] = [.8, -.0000001]
        x[:, 2] = [-1.0000001, -.2]
        y = validate_observation(x)
        self.assertEqual(float(y[1, 0]), 0.)
        self.assertEqual(float(y[0, 2]), float(x[0, 2]))
        self.assertAlmostEqual(float(y[1, 2]), -.2)

    def test_real_violations_still_fail(self):
        for index, value in [(0, -.0001), (1, 1.01), (1, -.0001),
                             (2, np.inf), (3, 1.0001), (22, 1.01), (0, np.nan)]:
            with self.subTest(index=index, value=value):
                x = self.observation()
                x[index] = value
                with self.assertRaises(ValueError):
                    validate_observation(x)

    def test_measured_mass_anomalies_remain_visible(self):
        x = np.stack([self.observation(), self.observation()])
        x[:, 0] = [1.25, 1.5]
        x[:, 2] = [1.2, -1.3]
        y = validate_observation(x)
        np.testing.assert_array_equal(y[:, 0], x[:, 0])
        np.testing.assert_array_equal(y[:, 2], x[:, 2])

    def test_five_requested_action_indices_and_previous_protocol_rejection(self):
        states = np.stack([self.observation() for _ in range(5)])
        states[:, -1] = [.2, .4, .6, .8, 1.]
        np.testing.assert_array_equal(validate_observation(states), states)
        for old_index in [.25, .5, .75]:
            with self.subTest(old_index=old_index):
                state = self.observation()
                state[-1] = old_index
                with self.assertRaises(ValueError):
                    validate_observation(state)

    def test_builder_preserves_next_and_terminal_request_indices(self):
        builder = RatioObservationBuilder()
        raw = np.asarray([[1., .5, 0., .4, 0., 0., 0., index]
                          for index in [.2, .4, .6, .8, 1., 1.]], dtype=np.float32)
        result = builder(raw, np.zeros((6, 16), dtype=np.float32))
        np.testing.assert_array_equal(result[:, -1], raw[:, -1])


if __name__ == "__main__":
    unittest.main()
