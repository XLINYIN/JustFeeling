"""Exercise real environment lifecycle methods on CPU without importing Isaac."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def load_file(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


OBJECTIVE = load_file("lifecycle_precision_objective", "environment/precision_objective.py")
PROTOCOL = load_file("lifecycle_action_protocol", "environment/action_protocol.py")


def extracted_environment():
    path = ROOT / "environment/physics_env.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                    and any(isinstance(method, ast.FunctionDef) and method.name == "_capture_reward_initial_mass"
                            for method in node.body))
    names = {
        "_capture_reward_initial_mass", "_sample_prepared_targets",
        "_build_policy_observation", "_get_observations", "_get_dones",
        "_precision_objective", "_compute_custom_reward", "_reset_idx", "step",
    }
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise AssertionError("expected lifecycle methods were not found")

    class Base:
        def _reset_idx(self, env_ids):
            pass

    node = ast.ClassDef(name="PhysicsMethods", bases=[ast.Name(id="Base", ctx=ast.Load())],
                        keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    scope = {
        "Base": Base, "np": np, "torch": torch,
        "compute_precision_objective": OBJECTIVE.compute_precision_objective,
        "decode_powder_action": PROTOCOL.decode_powder_action,
        "MotionKind": SimpleNamespace(INCLINE="incline", SHAKE="shake", ROLL="roll"),
    }
    exec(compile(module, str(path), "exec"), scope)
    return scope["PhysicsMethods"]


ENV_CLASS = extracted_environment()


def environment():
    env = ENV_CLASS()
    env.num_envs, env.device = 2, "cpu"
    env.cfg = SimpleNamespace(
        use_target_ratio=True, target_ratio_range=(.2, .8), target_mass_kg=.5,
        randomize_target_mass=False, success_tolerance_ratio=.02,
        reward_progress_weight=1., reward_step_cost=.005,
        reward_success_bonus=1., reward_precision_bonus=2.,
        reward_overshoot_penalty=2., reward_overshoot_error_weight=1.,
        reward_timeout_penalty=2., reward_timeout_error_weight=1.,
        reward_step_drop_limit=.2, reward_step_drop_weight=2.,
        initial_spoon_position=(0., 0., 0.), initial_spoon_rpy_degrees=(0., 0., 0.),
        macro_settle_time_s=.5, restore_speed_factor=.15, auto_prepare_resets=False,
        max_policy_actions=5, policy_end_roll_degrees=5., roll_speed_factor=.15, policy_incline_speed_factor=.15,
    )
    env.metrics = SimpleNamespace(mass_on_spoon_kg=torch.tensor([100., 50.]))
    env.get_powder_metrics = lambda *args, **kwargs: env.metrics
    env._env_ids = lambda ids=None: list(range(2)) if ids is None else list(ids)
    env._reward_initial_mass_kg = torch.tensor([100., 50.])
    env._target_masses_kg = np.array([50., 20.])
    env._target_rng = np.random.default_rng(19)
    env._action_mass_before_kg = torch.tensor([100., 50.])
    env._last_action_mass_change_kg = torch.zeros(2)
    env._last_policy_action = torch.full((2, 3), .25)
    env._angle_of_repose_degrees = np.array([30., 30.])
    env._pending_initial_preparation = np.zeros(2, dtype=bool)
    env._previous_mass_on_spoon_kg = torch.zeros(2)
    env._previous_mass_valid = torch.ones(2, dtype=torch.bool)
    env._cached_policy_observation = None
    env.macro_action_complete = True
    env._defer_macro_evaluation = env._initial_preparation_active = False
    env._episode_action_count = torch.zeros(2, dtype=torch.long)
    env._last_evaluated_action_count = torch.zeros(2, dtype=torch.long)
    env._precision_result = None
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.max_episode_length = 100
    for name in ("_success", "_overshoot", "_last_evaluated_success", "_last_evaluated_overshoot", "_last_evaluated_timeout"):
        setattr(env, name, torch.zeros(2, dtype=torch.bool))
    for name in ("_last_evaluated_mass_kg", "_last_evaluated_before_mass_kg", "_last_evaluated_initial_mass_kg", "_last_evaluated_target_mass_kg"):
        setattr(env, name, torch.zeros(2))
    env._last_evaluated_observation = torch.zeros((2, 8))
    env._next_refill_seeds = {}
    env._spoon_positions = np.zeros((2, 3))
    env._spoon_rpys = np.zeros((2, 3))
    env._env_origins = np.zeros((2, 3))
    for name in ("_randomize_powder_material", "_cancel_macro_action", "_write_spoon_pose", "_restore_rigid_grain_blocks"):
        setattr(env, name, lambda *args, **kwargs: None)
    return env


class InitialMassLifecycleTests(unittest.TestCase):
    def test_reset_reference_is_measured_and_target_is_fresh_continuous_fraction(self):
        env = environment()
        env._total_charge_mass_kg = lambda env_id: (_ for _ in ()).throw(AssertionError("theoretical mass used"))
        env.metrics.mass_on_spoon_kg.copy_(torch.tensor([80., 40.]))
        env._capture_reward_initial_mass([0, 1])
        env.metrics.mass_on_spoon_kg.zero_()
        torch.testing.assert_close(env._reward_initial_mass_kg, torch.tensor([80., 40.]))
        seen = []
        for _ in range(32):
            env._sample_prepared_targets([0, 1])
            ratios = env._target_masses_kg / np.array([80., 40.])
            self.assertTrue(np.all((ratios >= .2) & (ratios <= .8)))
            seen.extend(ratios)
        self.assertGreater(len(set(seen)), 60)

    def test_repeated_reads_do_not_erase_complete_action_mass_change(self):
        env = environment()
        env.metrics.mass_on_spoon_kg.copy_(torch.tensor([51., 35.]))
        terminated, truncated = env._get_dones()
        self.assertEqual(terminated.tolist(), [True, False])
        self.assertFalse(truncated.any())
        before = env._last_action_mass_change_kg.clone()
        first = env._get_observations()["policy"].clone()
        second = env._get_observations()["policy"]
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(second[:, :3], torch.tensor([[.51, .5, .49], [.7, .4, .3]]))
        torch.testing.assert_close(env._last_action_mass_change_kg, before)

    def test_reset_one_slot_preserves_other_slot_history_and_terminal_snapshot(self):
        env = environment()
        env.metrics.mass_on_spoon_kg.copy_(torch.tensor([51., 35.]))
        env._get_dones()
        terminal = env._last_evaluated_observation.clone()
        still_active = env._get_observations()["policy"][1].clone()
        env._reset_idx([0])
        env.metrics.mass_on_spoon_kg[0] = 80.
        env._capture_reward_initial_mass([0])
        env._sample_prepared_targets([0])
        env._pending_initial_preparation[0] = False
        current = env._get_observations()["policy"]
        torch.testing.assert_close(current[1], still_active)
        self.assertEqual(float(current[0, 2]), 0.)
        self.assertAlmostEqual(float(current[0, 7]), .2)
        self.assertEqual(float(env._reward_initial_mass_kg[1]), 50.)
        self.assertEqual(float(env._target_masses_kg[1]), 20.)
        torch.testing.assert_close(env._last_evaluated_observation, terminal)
        torch.testing.assert_close(env._last_evaluated_initial_mass_kg, torch.tensor([100., 50.]))
        torch.testing.assert_close(env._last_evaluated_mass_kg, torch.tensor([51., 35.]))
        torch.testing.assert_close(env._last_evaluated_target_mass_kg, torch.tensor([50., 20.]))

    def test_intermediate_physics_boundaries_do_not_finish_or_change_feedback(self):
        env = environment()
        cached = env._get_observations()["policy"].clone()
        env.macro_action_complete = False
        env.metrics.mass_on_spoon_kg.zero_()
        terminated, truncated = env._get_dones()
        self.assertFalse(terminated.any() | truncated.any())
        torch.testing.assert_close(env._get_observations()["policy"], cached)
        torch.testing.assert_close(env._last_action_mass_change_kg, torch.zeros(2))

    def test_pending_reset_slot_has_first_action_index_and_no_reward(self):
        env = environment()
        env._pending_initial_preparation[0] = True
        env._episode_action_count[0] = 5
        env.metrics.mass_on_spoon_kg.copy_(torch.tensor([0., 35.]))
        self.assertAlmostEqual(float(env._get_observations()["policy"][0, 7]), .2)
        terminated, truncated = env._get_dones()
        self.assertFalse(bool(terminated[0] | truncated[0]))
        for key in ("reward_total", "reward_step_drop_penalty", "step_drop_ratio", "step_drop_excess_ratio"):
            self.assertEqual(float(env._precision_result[key][0]), 0.)
        self.assertAlmostEqual(float(env._precision_result["reward_step_drop_penalty"][1]), -.2)

    def test_drop_penalty_includes_all_four_stages_and_is_evaluated_once(self):
        env = environment()
        calls = []

        def macro(kind, amplitudes, speeds, *, settle_time_s, evaluate):
            calls.append((kind, evaluate))
            env._defer_macro_evaluation = not evaluate
            # Each physical stage loses .1 M0; the complete action loses .4 M0.
            env.metrics.mass_on_spoon_kg.sub_(torch.tensor([10., 5.]))
            terminated, truncated = env._get_dones()
            if evaluate:
                rewards = env._compute_custom_reward(env.metrics)
            else:
                self.assertIsNone(env._precision_result)
                self.assertFalse(terminated.any() | truncated.any())
                rewards = torch.zeros(2)
            return env._get_observations(), rewards, terminated, truncated, {
                "macro_action": {"internal_env_steps": 1, "simulated_time_s": .01}
            }

        env.step_macro = macro
        _, rewards, done, truncated, extras = env.step(torch.zeros((2, 3)))
        self.assertEqual(calls, [("incline", False), ("shake", False), ("incline", False), ("roll", True)])
        self.assertFalse(done.any() | truncated.any())
        self.assertEqual(extras["task_outcome"]["mass_before_kg"], [100., 50.])
        self.assertEqual(extras["task_outcome"]["mass_on_spoon_kg"], [60., 30.])
        torch.testing.assert_close(torch.tensor(extras["task_outcome"]["step_drop_ratio"]), torch.full((2,), .4))
        torch.testing.assert_close(torch.tensor(extras["task_outcome"]["reward_step_drop_penalty"]), torch.full((2,), -.4))
        torch.testing.assert_close(rewards, torch.full((2,), -.005))

    def test_step_reports_pre_reset_mass_target_and_observation(self):
        env = environment()
        env.cfg.auto_prepare_resets = True
        calls = []

        def macro(kind, amplitudes, speeds, *, settle_time_s, evaluate):
            calls.append((kind, evaluate))
            if kind == "roll":
                self.assertEqual((amplitudes, speeds, settle_time_s), (5., .15, .5))
            if kind == "incline":
                self.assertEqual(speeds, .15)
            if kind == "shake":
                self.assertEqual(speeds, [.2, .2])
            if evaluate:
                env.metrics.mass_on_spoon_kg.copy_(torch.tensor([51., 20.5]))
                terminated, truncated = env._get_dones()
                rewards = env._compute_custom_reward(env.metrics)
                env._reset_idx([0, 1])
                env.metrics.mass_on_spoon_kg.copy_(torch.tensor([200., 100.]))
            else:
                terminated = truncated = torch.zeros(2, dtype=torch.bool)
                rewards = torch.zeros(2)
            return env._get_observations(), rewards, terminated, truncated, {
                "macro_action": {"internal_env_steps": 1, "simulated_time_s": .01}
            }

        def prepare():
            env._capture_reward_initial_mass([0, 1])
            env._sample_prepared_targets([0, 1])
            env._pending_initial_preparation[:] = False
            return env._get_observations()["policy"], {"completed": True}

        env.step_macro, env.prepare_pending_resets = macro, prepare
        current, rewards, terminated, truncated, extras = env.step(torch.ones((2, 3)))
        self.assertEqual(calls, [("incline", False), ("shake", False), ("incline", False), ("roll", True)])
        self.assertTrue(terminated.all())
        self.assertFalse(truncated.any())
        self.assertEqual(extras["task_outcome"]["initial_mass_kg"], [100., 50.])
        self.assertEqual(extras["task_outcome"]["target_mass_kg"], [50., 20.])
        self.assertEqual(extras["task_outcome"]["mass_on_spoon_kg"], [51., 20.5])
        torch.testing.assert_close(extras["terminal_observation"][:, :3],
                                   torch.tensor([[.51, .5, .49], [.41, .4, .59]]))
        torch.testing.assert_close(current["policy"][:, 0], torch.ones(2))
        torch.testing.assert_close(rewards, torch.tensor([1.905, 1.805]))
        torch.testing.assert_close(torch.tensor(extras["task_outcome"]["step_drop_ratio"]), torch.tensor([.49, .59]))
        torch.testing.assert_close(torch.tensor(extras["task_outcome"]["step_drop_excess_ratio"]), torch.tensor([.29, .39]))
        torch.testing.assert_close(torch.tensor(extras["task_outcome"]["reward_step_drop_penalty"]), torch.tensor([-.58, -.78]))
        self.assertTrue(all(not row["roll_ignored"] and row["roll_amplitude_degrees"] == 5.
                            for row in extras["composite_action"]["per_env"]))


if __name__ == "__main__":
    unittest.main()
