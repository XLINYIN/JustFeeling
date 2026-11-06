"""Behavioral checks for complete-task precision rewards without Isaac."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "precision_objective_under_test", ROOT / "environment/precision_objective.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
objective = MODULE.compute_precision_objective


def evaluate(before, after, target=50.0, initial=100.0, timeout=False):
    return objective(
        torch.as_tensor(before, dtype=torch.float64),
        torch.as_tensor(after, dtype=torch.float64),
        torch.as_tensor(target, dtype=torch.float64),
        torch.as_tensor(initial, dtype=torch.float64),
        torch.as_tensor(timeout, dtype=torch.bool),
    )


class PrecisionObjectiveTests(unittest.TestCase):
    def test_success_boundary_direction_and_timeout_precedence(self):
        result = evaluate(
            [100.0] * 6,
            [51.999, 52.0, 48.0, 48.001, 45.0, 55.0],
            timeout=[True] * 6,
        )
        self.assertEqual(result["success"].tolist(), [True, False, False, True, False, False])
        self.assertEqual(result["overshoot"].tolist(), [False, False, True, False, True, False])
        self.assertEqual(result["timeout"].tolist(), [False, True, False, False, False, True])
        self.assertTrue(torch.all(
            result["success"].int() + result["overshoot"].int() + result["timeout"].int() == 1
        ))

    def test_same_absolute_accuracy_has_same_reward_across_targets(self):
        result = evaluate([30.0, 90.0], [21.0, 81.0], target=[20.0, 80.0])
        torch.testing.assert_close(result["error_after"], torch.tensor([.01, .01], dtype=torch.float64))
        self.assertTrue(result["success"].all())
        self.assertEqual(result["reward_total"][0], result["reward_total"][1])
        # Final accuracy contributes 2, progress .09, and one action costs .005.
        torch.testing.assert_close(result["reward_total"], torch.tensor([2.085, 2.085], dtype=torch.float64))

    def test_mass_unit_change_does_not_change_reward_or_classification(self):
        grams = evaluate([1.0, .6], [.51, .45], target=.5, initial=1.0, timeout=True)
        milligrams = evaluate([1000.0, 600.0], [510.0, 450.0], target=500.0, initial=1000.0, timeout=True)
        for key in grams:
            with self.subTest(key=key):
                torch.testing.assert_close(grams[key], milligrams[key])

    def test_progress_rewards_the_change_and_costs_an_unproductive_action(self):
        unchanged = evaluate(60.0, 60.0)
        reduced = evaluate(60.0, 55.0)
        increased = evaluate(60.0, 65.0)
        self.assertAlmostEqual(float(unchanged["reward_total"]), -.005)
        self.assertAlmostEqual(float(reduced["reward_total"]), .045)
        self.assertAlmostEqual(float(increased["reward_total"]), -.055)
        self.assertAlmostEqual(float(reduced["mass_change_ratio"]), -.05)
        self.assertFalse(bool(reduced["success"] | reduced["overshoot"] | reduced["timeout"]))

    def test_progress_does_not_repeat_the_remaining_error_penalty(self):
        direct = evaluate(100.0, 51.0)
        first = evaluate(100.0, 70.0)
        second = evaluate(70.0, 51.0)
        # The original process/terminal objective still telescopes; only the
        # separate drop constraint distinguishes large and small actions.
        direct_base = direct["reward_progress"] + direct["reward_terminal"]
        split_base = sum(row["reward_progress"] + row["reward_terminal"] for row in (first, second))
        self.assertAlmostEqual(float(direct_base - split_base), .005)
        self.assertAlmostEqual(float(direct["reward_step_drop_penalty"]), -.58)
        self.assertAlmostEqual(float(first["reward_step_drop_penalty"] + second["reward_step_drop_penalty"]), -.2)
        self.assertLess(float(direct["reward_total"]), float(first["reward_total"] + second["reward_total"]))
        self.assertEqual(float(first["reward_terminal"]), 0.0)

    def test_drop_threshold_and_unclipped_excess(self):
        result = evaluate([100.] * 6, [85., 80., 75., 70., 60., 0.], target=20.)
        torch.testing.assert_close(result["step_drop_ratio"],
                                   torch.tensor([.15, .2, .25, .3, .4, 1.], dtype=torch.float64))
        torch.testing.assert_close(result["step_drop_excess_ratio"],
                                   torch.tensor([0., 0., .05, .1, .2, .8], dtype=torch.float64))
        torch.testing.assert_close(result["reward_step_drop_penalty"],
                                   torch.tensor([0., 0., -.1, -.2, -.4, -1.6], dtype=torch.float64))
        # Exceeding the drop threshold is a soft cost, not an early termination.
        self.assertFalse(bool(result["success"][2] | result["overshoot"][2] | result["timeout"][2]))
        self.assertAlmostEqual(float(result["mass_change_ratio"][-1]), -1.)

    def test_drop_penalty_is_additive_on_every_outcome(self):
        # Nonterminal, success, overshoot and timeout all incur the same
        # .3 M0 drop and therefore the same -.2 penalty.
        result = evaluate([90., 80., 70., 90.], [60., 50., 40., 60.],
                          timeout=[False, True, True, True])
        self.assertEqual(result["success"].tolist(), [False, True, False, False])
        self.assertEqual(result["overshoot"].tolist(), [False, False, True, False])
        self.assertEqual(result["timeout"].tolist(), [False, False, False, True])
        torch.testing.assert_close(result["reward_step_drop_penalty"], torch.full((4,), -.2, dtype=torch.float64))
        torch.testing.assert_close(result["reward_total"],
                                   result["reward_progress"] + result["reward_terminal"] - .2)

    def test_drop_uses_fixed_reset_mass_and_preserves_mass_increase(self):
        result = evaluate([100., 60., 40.], [75., 35., 45.], target=[80., 20., 30.], initial=100.)
        torch.testing.assert_close(result["step_drop_ratio"], torch.tensor([.25, .25, -.05], dtype=torch.float64))
        torch.testing.assert_close(result["reward_step_drop_penalty"], torch.tensor([-.1, -.1, 0.], dtype=torch.float64))
        torch.testing.assert_close(result["mass_change_ratio"], -result["step_drop_ratio"])

    def test_invalid_drop_parameters_are_rejected(self):
        for values in ({"step_drop_limit": 0.}, {"step_drop_limit": 1.},
                       {"step_drop_limit": float("nan")}, {"step_drop_weight": -.1},
                       {"step_drop_weight": float("inf")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                objective(100., 75., 50., 100., False, **values)

    def test_terminal_precision_is_continuous_and_rewards_better_successes(self):
        result = evaluate([100.0] * 3, [50.0, 51.0, 51.99])
        self.assertTrue(result["success"].all())
        torch.testing.assert_close(
            result["reward_terminal"], torch.tensor([3.0, 2.0, 1.01], dtype=torch.float64)
        )

    def test_overshoot_penalty_grows_past_large_errors_without_clipping(self):
        result = evaluate([100.0] * 3, [48.0, 40.0, 0.0], timeout=True)
        self.assertTrue(result["overshoot"].all())
        self.assertFalse(result["timeout"].any())
        torch.testing.assert_close(
            result["reward_terminal"], torch.tensor([-2.0, -6.0, -26.0], dtype=torch.float64)
        )

    def test_timeout_uses_remaining_error_when_not_success_or_overshoot(self):
        result = evaluate([100.0, 100.0], [52.0, 60.0], timeout=True)
        self.assertTrue(result["timeout"].all())
        torch.testing.assert_close(
            result["reward_terminal"], torch.tensor([-3.0, -7.0], dtype=torch.float64)
        )


if __name__ == "__main__":
    unittest.main()
