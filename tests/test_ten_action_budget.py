"""Exercise actual tensor-only environment methods without starting Isaac Lab."""
from pathlib import Path
from types import SimpleNamespace, MethodType
import ast
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'weighing')]
from experiment_config import load_experiment_config, apply_task_config
from environment.precision_objective import compute_precision_objective
from ratio_observation import RatioObservationBuilder, validate_observation


def environment(counts, masses):
    # Compile the production methods themselves; only simulator state is stubbed.
    tree = ast.parse((ROOT / 'environment/physics_env.py').read_text(encoding='utf-8'))
    names = {'_build_policy_observation', '_precision_objective'}
    methods = [n for c in tree.body if isinstance(c, ast.ClassDef)
               for n in c.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(methods) == len(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__',
        names=[ast.alias(name='annotations')], level=0), *methods], type_ignores=[])
    namespace = {'torch': torch, 'compute_precision_objective': compute_precision_objective}
    exec(compile(ast.fix_missing_locations(module), 'physics_env_tensor_methods', 'exec'), namespace)
    cfg = SimpleNamespace()
    apply_task_config(cfg, load_experiment_config(ROOT / 'configs/hybrid_4x12.json'))
    n = len(counts)
    env = SimpleNamespace(cfg=cfg, device='cpu', _episode_action_count=torch.tensor(counts),
        _reward_initial_mass_kg=torch.ones(n), _target_masses_kg=np.full(n, .3),
        _angle_of_repose_degrees=np.full(n, 32.), _last_action_mass_change_kg=torch.zeros(n),
        _last_policy_action=torch.zeros(n, 3), _pending_initial_preparation=np.zeros(n, dtype=bool),
        _action_mass_before_kg=torch.ones(n))
    for name in names:
        setattr(env, name, MethodType(namespace[name], env))
    return env, SimpleNamespace(mass_on_spoon_kg=torch.tensor(masses))


class TenActionTests(unittest.TestCase):
    def test_observation_has_all_ten_requested_indices(self):
        env, metrics = environment(list(range(10)), [.8] * 10)
        raw = env._build_policy_observation(metrics.mass_on_spoon_kg)
        obs = RatioObservationBuilder()(raw.numpy(), np.zeros((10, 16), dtype=np.float32))
        np.testing.assert_allclose(obs[:, -1], np.arange(1, 11) / 10, atol=1e-7)
        for bad in (0., .05, .15, 1.1):
            invalid = obs[:1].copy(); invalid[0, -1] = bad
            with self.assertRaises(ValueError): validate_observation(invalid)

    def test_fifth_and_ninth_continue_tenth_settles(self):
        env, metrics = environment([5, 9, 10, 10, 10], [.8, .8, .8, .3, .1])
        result = env._precision_objective(metrics)
        self.assertEqual(result['timeout'].tolist(), [False, False, True, False, False])
        self.assertEqual(result['success'].tolist(), [False, False, False, True, False])
        self.assertEqual(result['overshoot'].tolist(), [False, False, False, False, True])
        self.assertAlmostEqual(float(result['reward_progress'][0]), .198, places=6)
        self.assertEqual(env.cfg.max_policy_actions, 10)
        self.assertEqual(env.cfg.reward_step_drop_limit, .2)

    def test_twenty_percent_drop_penalty(self):
        env, metrics = environment([1, 1, 1, 1], [.9, .8, .7, .5])
        result = env._precision_objective(metrics)
        torch.testing.assert_close(result['reward_step_drop_penalty'],
            torch.tensor([0., 0., -.2, -.6]), atol=1e-6, rtol=0)


if __name__ == '__main__': unittest.main(verbosity=2)
