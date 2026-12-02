"""Regression for composing independent physics-tick trajectories without padding."""
import unittest
from types import SimpleNamespace

import numpy as np

from environment.policy_motion import plan_policy_motion


def command(name, axis, ticks):
    return SimpleNamespace(kind=SimpleNamespace(value=name), amplitude=ticks,
                           speed_factor=.15, axis=axis)


class TickController:
    """Each test command changes one coordinate at a constant rate for N ticks."""

    def reset(self, pose):
        self.pose = pose.copy()

    def start(self, command):
        self.axis = command.axis
        self.remaining = command.amplitude
        return self.remaining == 0

    def update(self):
        self.pose[self.axis] += 1
        self.remaining -= 1
        return self.pose, self.remaining == 0


class PolicyTimingTest(unittest.TestCase):
    def test_no_shared_barrier_or_settle_between_moving_stages(self):
        for incline_ticks, shake_ticks in ((2, 7), (8, 3), (0, 4)):
            with self.subTest(incline_ticks=incline_ticks, shake_ticks=shake_ticks):
                plan = plan_policy_motion(TickController(), np.zeros(6), [
                    ("incline", command("incline", 4, incline_ticks), 0),
                    ("shake", command("shake", 0, shake_ticks), 0),
                    ("restore", command("incline", 4, 2), 5),
                    ("roll", command("roll", 3, 3), 5),
                ], 100)
                incline, shake, restore, roll = plan.stages
                self.assertEqual(incline["motion_end_tick"], shake["start_tick"])
                self.assertEqual(shake["motion_end_tick"], restore["start_tick"])
                self.assertEqual(shake["start_tick"], incline_ticks)
                self.assertEqual(restore["start_tick"], incline_ticks + shake_ticks)
                self.assertEqual(plan.poses[shake["start_tick"], 0], 1.)
                self.assertEqual(plan.poses[restore["start_tick"], 4], incline_ticks + 1.)
                for stage in (restore, roll):
                    self.assertEqual(stage["end_tick"] - stage["motion_end_tick"], 5)
                    final = plan.poses[stage["motion_end_tick"] - 1]
                    np.testing.assert_array_equal(
                        plan.poses[stage["motion_end_tick"]:stage["end_tick"]],
                        np.tile(final, (5, 1)),
                    )
                self.assertEqual(roll["end_tick"], len(plan.poses))


if __name__ == "__main__":
    unittest.main()
