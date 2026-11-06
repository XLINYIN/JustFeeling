"""Verify physical bounds while retaining the three-channel policy interface."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "precision_action_protocol_under_test", ROOT / "environment/action_protocol.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
decode = MODULE.decode_powder_action


class PrecisionActionProtocolTests(unittest.TestCase):
    def test_physical_endpoints_and_midpoint(self):
        for normalized, amplitude, speed, incline in (
            (0., .002, .1, 0.), (.5, .007, .15, 10.), (1., .012, .2, 20.),
        ):
            with self.subTest(normalized=normalized):
                action = decode([normalized] * 3)
                self.assertAlmostEqual(action.shake_distance_m, amplitude)
                self.assertAlmostEqual(action.shake_speed_factor, speed)
                self.assertAlmostEqual(action.shake_incline_degrees, incline)

    def test_perception_mapping_does_not_shrink_with_policy_actions(self):
        for normalized, amplitude, speed in ((0., .002, .1), (.5, .009, .175), (1., .016, .25)):
            with self.subTest(normalized=normalized):
                probe = MODULE.decode_probe_action([1., normalized, normalized])
                self.assertEqual(probe.kind, "shake")
                self.assertAlmostEqual(probe.amplitude, amplitude)
                self.assertAlmostEqual(probe.speed_factor, speed)
        incline = MODULE.decode_probe_action([0., 1., 1.])
        self.assertEqual(incline.amplitude, 30.)
        self.assertEqual(incline.speed_factor, .15)

    def test_only_three_finite_normalized_channels_are_accepted(self):
        for values in ([0.] * 2, [0.] * 4, [np.nan, 0., 0.], [-.01, 0., 0.], [1.01, 0., 0.]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                decode(values)


if __name__ == "__main__":
    unittest.main()
