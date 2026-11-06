import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'weighing'))
from experiment_config import apply_task_config, load_experiment_config, ExperimentConfigError


class CurriculumThresholdTests(unittest.TestCase):
    def test_five_action_drop_penalty_config_reaches_environment(self):
        config = load_experiment_config(ROOT / 'configs/latent_observation.json')
        environment = SimpleNamespace()
        apply_task_config(environment, config)
        self.assertEqual(environment.max_policy_actions, 5)
        self.assertEqual(environment.reward_step_drop_limit, .2)
        self.assertEqual(environment.reward_step_drop_weight, 2.)
        self.assertEqual(environment.target_ratio_range, (.2, .8))
        self.assertEqual(environment.success_tolerance_ratio, .02)
        self.assertEqual(environment.policy_end_roll_degrees, 5.)
        self.assertEqual(environment.roll_speed_factor, .15)
        self.assertEqual(environment.policy_incline_speed_factor, .15)
        self.assertEqual(environment.restore_speed_factor, .15)
        self.assertEqual(config['training']['fixed_alpha'], .2)

    def test_progression_threshold_is_independent_of_task_success(self):
        raw = json.loads((ROOT / 'configs/latent_observation.json').read_text())
        raw['data_root'] = str(ROOT)
        raw['curriculum']['threshold'] = .03
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(raw))
            config = load_experiment_config(path)
            self.assertEqual(config['curriculum']['threshold'], .03)
            self.assertEqual(config['target']['success_tolerance'], .02)
            self.assertEqual(config['reward'], raw['reward'])
            for invalid in [0, -0.1, 1, float('nan')]:
                raw['curriculum']['threshold'] = invalid
                path.write_text(json.dumps(raw))
                with self.assertRaises(ExperimentConfigError):
                    load_experiment_config(path)
