"""Recovery and protocol isolation checks using tiny CPU SAC checkpoints."""
from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "weighing"))
from sac_agent import PowderSACAgent, SACConfig


PROTOCOL = {
    "schema": "precision_reset_initial_mass_drop20_v2",
    "target": {"ratio_range": [.2, .8], "denominator": "reset_initial_mass", "success_tolerance": .02},
    "action": {"shake_mm": [2., 12.], "speed_factor": [.1, .2], "incline_deg": [0., 20.]},
    "reward": {"progress_weight": 1., "step_cost": .005, "step_drop_limit": .2, "step_drop_weight": 2.},
    "termination": {"max_actions": 5},
    "observation": {"requested_action_index_divisor": 5},
}


def new_agent(protocol=None, seed=7):
    return PowderSACAgent(SACConfig(
        observation_dim=23, action_dim=3,
        actor_hidden_dims=(8,), critic_hidden_dims=(8,),
        replay_capacity=8, batch_size=2,
        reward_schema="precision_reset_initial_mass_drop20_v2",
        training_protocol=copy.deepcopy(PROTOCOL if protocol is None else protocol),
    ), device="cpu", seed=seed)


def add_transition(agent, reward):
    observation = np.zeros(23, dtype=np.float32)
    observation[:2] = [1., .5]
    observation[-1] = .2
    agent.replay.add(observation, [.1, .2, .3], reward, observation, True)


def fallback_loader():
    """Import the actual recovery function without importing Isaac's worker."""
    path = ROOT / "weighing/multi_gpu_parallel_worker.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_load_checkpoint_with_fallback")
    scope = {"Path": Path, "json": json}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    return scope["_load_checkpoint_with_fallback"]


class PrecisionCheckpointTests(unittest.TestCase):
    def test_current_and_previous_checkpoints_restore_distinct_training_states(self):
        with tempfile.TemporaryDirectory(prefix="precision-checkpoint-test-") as directory:
            path = Path(directory) / "sac_shared.pt"
            source = new_agent()
            add_transition(source, 2.085)
            source.environment_steps, source.gradient_steps = 100, 90
            source.training_state = {"curriculum_stage": 1, "curriculum_batch_index": 12}
            source.save(path)
            old_actor = {k: v.clone() for k, v in source.actor.state_dict().items()}
            add_transition(source, -2.005)
            source.environment_steps, source.gradient_steps = 101, 91
            source.training_state = {"curriculum_stage": 2, "curriculum_batch_index": 13}
            with torch.no_grad():
                next(source.actor.parameters()).add_(.25)
            source.save(path)
            self.assertTrue(path.with_name(path.name + ".prev").is_file())

            resumed = new_agent(seed=19)
            resumed.load(path)
            self.assertEqual((resumed.environment_steps, resumed.gradient_steps, len(resumed.replay)), (101, 91, 2))
            self.assertEqual(resumed.training_state, {"curriculum_stage": 2, "curriculum_batch_index": 13})
            for key, value in source.actor.state_dict().items():
                torch.testing.assert_close(resumed.actor.state_dict()[key], value)
            np.testing.assert_array_equal(resumed.replay.state_dict()["rewards"], source.replay.state_dict()["rewards"])

            previous = new_agent(seed=23)
            previous.load(path.with_name(path.name + ".prev"))
            self.assertEqual((previous.environment_steps, previous.gradient_steps, len(previous.replay)), (100, 90, 1))
            self.assertEqual(previous.training_state, {"curriculum_stage": 1, "curriculum_batch_index": 12})
            for key, value in old_actor.items():
                torch.testing.assert_close(previous.actor.state_dict()[key], value)

    def test_protocol_changes_are_rejected_before_mutating_agent(self):
        modifications = {
            "success_tolerance": lambda p: p["target"].update(success_tolerance=.05),
            "action_range": lambda p: p["action"].update(shake_mm=[2., 15.]),
            "step_cost": lambda p: p["reward"].update(step_cost=.01),
            "step_drop_limit": lambda p: p["reward"].update(step_drop_limit=.3),
            "step_drop_weight": lambda p: p["reward"].update(step_drop_weight=0.),
            "old_budget": lambda p: p["termination"].update(max_actions=4),
            "old_observation_index": lambda p: p["observation"].update(requested_action_index_divisor=4),
        }
        with tempfile.TemporaryDirectory(prefix="precision-checkpoint-test-") as directory:
            path = Path(directory) / "sac_shared.pt"
            source = new_agent()
            source.save(path)
            for name, change in modifications.items():
                with self.subTest(name=name):
                    protocol = copy.deepcopy(PROTOCOL)
                    change(protocol)
                    recipient = new_agent(protocol, seed=31)
                    recipient.environment_steps = 313
                    before = {k: v.clone() for k, v in recipient.actor.state_dict().items()}
                    with self.assertRaises(ValueError):
                        recipient.load(path)
                    self.assertEqual(recipient.environment_steps, 313)
                    self.assertEqual(len(recipient.replay), 0)
                    for key, value in before.items():
                        torch.testing.assert_close(recipient.actor.state_dict()[key], value)

    def test_corrupt_primary_recovers_previous_and_empty_directory_starts_fresh(self):
        load = fallback_loader()
        with tempfile.TemporaryDirectory(prefix="precision-checkpoint-test-") as directory:
            path = Path(directory) / "sac_shared.pt"
            recipient = new_agent(seed=17)
            self.assertIsNone(load(recipient, path, rank=0))
            source = new_agent()
            add_transition(source, 2.085)
            source.environment_steps, source.gradient_steps = 100, 90
            source.training_state = {"curriculum_stage": 1, "curriculum_batch_index": 12}
            source.save(path)
            source.environment_steps = 200
            source.save(path)
            path.write_bytes(b"interrupted checkpoint write")
            with contextlib.redirect_stdout(io.StringIO()):
                recovered_path = load(recipient, path, rank=0)
            self.assertEqual(recovered_path, path.with_name(path.name + ".prev"))
            self.assertEqual((recipient.environment_steps, recipient.gradient_steps, len(recipient.replay)), (100, 90, 1))
            self.assertEqual(recipient.training_state["curriculum_batch_index"], 12)

    def test_old_reward_schema_and_missing_protocol_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="precision-checkpoint-test-") as directory:
            path = Path(directory) / "sac_shared.pt"
            source = new_agent()
            source.save(path)
            original = torch.load(path, weights_only=False)
            for kind in ("old_reward_schema", "previous_precision_schema", "missing_protocol", "old_format"):
                with self.subTest(kind=kind):
                    payload = copy.deepcopy(original)
                    if kind == "old_reward_schema":
                        payload["config"]["reward_schema"] = "reset_initial_mass_v1_success_lt_0.05"
                    elif kind == "previous_precision_schema":
                        payload["config"]["reward_schema"] = "precision_reset_initial_mass_v1"
                    elif kind == "missing_protocol":
                        del payload["config"]["training_protocol"]
                    else:
                        payload["format_version"] = 1
                    torch.save(payload, path)
                    recipient = new_agent(seed=41)
                    before = {k: v.clone() for k, v in recipient.actor.state_dict().items()}
                    with self.assertRaises(ValueError):
                        recipient.load(path)
                    for key, value in before.items():
                        torch.testing.assert_close(recipient.actor.state_dict()[key], value)


if __name__ == "__main__":
    unittest.main()
