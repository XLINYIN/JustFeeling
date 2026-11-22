"""Cross-check selected probes, executed actions, history and fresh-run boundaries."""
from pathlib import Path
import json,sys,unittest,copy,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'weighing')]
from perception.model import ACTIONS,selected_features,MODEL_VERSION
from environment.action_protocol import decode_powder_action,action_history
from experiment_config import load_experiment_config
from tools.select_5090 import select
from perception_adapter import EpisodeLatentProvider

class LowAngleTests(unittest.TestCase):
    def test_actions_and_observation_history(self):
        self.assertEqual(ACTIONS,((.1,0.),(.1,5.),(.1,10.),(.15,5.),(.15,10.)))
        for mode in [0,1]:
            for fraction in np.linspace(0,1,101):
                p=decode_powder_action([mode,fraction]);angle=15*fraction if mode==0 else 10*fraction
                self.assertAlmostEqual(p.shake_incline_degrees,angle)
                self.assertEqual(p.shake_distance_m,.008)
                self.assertEqual(p.shake_speed_factor,.1 if mode==0 else .15)
                np.testing.assert_allclose(action_history([mode,fraction]),[6/14,mode,angle/20])
        rows=[dict(shake_mm=8,shake_speed_factor=v,incline_deg=a,retention_ratio=.7) for v,a in ACTIONS]
        self.assertEqual(len(selected_features(rows)),5)
        rows[-1]['incline_deg']=20
        with self.assertRaises(ValueError):selected_features(rows)

    def test_production_contract_and_old_range_rejected(self):
        p=ROOT/'configs/hybrid_4x12.json';c=load_experiment_config(p)
        self.assertEqual(c['schema_version'],11)
        self.assertEqual(c['termination']['max_actions'],10)
        self.assertEqual(c['reward']['step_cost'],.002)
        self.assertEqual(c['curriculum']['threshold'],.04)
        self.assertEqual(c['target']['success_tolerance'],.02)
        self.assertEqual(c['reward']['step_drop_limit'],.20)
        self.assertEqual(c['action']['incline_degrees_by_mode'],[[0,15],[0,10]])
        self.assertEqual(c['distributed'],dict(workers_per_gpu=4,num_envs_per_worker=12,communication_backend='gloo_cpu'))
        self.assertNotIn('bootstrap_checkpoint',c);self.assertNotIn('resume_best',c)
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            assert Path(t).resolve().is_relative_to((ROOT/'verification').resolve())
            wrong=copy.deepcopy(c);wrong['action']['incline_degrees_by_mode']=[[0,15],[15,20]]
            path=Path(t)/'wrong.json';path.write_text(json.dumps(wrong))
            with self.assertRaises(ValueError):load_experiment_config(path)

    def test_encoder_is_new_and_frozen(self):
        self.assertIn('lowangle',MODEL_VERSION)
        p=EpisodeLatentProvider(ROOT/'data/probes.jsonl.gz',ROOT/'data/perception_best.pt')
        self.assertFalse(any(x.requires_grad for x in p.encoder.parameters()))
        self.assertEqual(len(p.records),3600)
        self.assertEqual(p.for_powder(next(iter(p.records))).z.shape,(16,))

    def test_all_visible_5090_selection_and_mask(self):
        text='0, GPU-a, NVIDIA GeForce RTX 5090\n1, GPU-b, NVIDIA H100\n2, GPU-c, NVIDIA GeForce RTX 5090\n'
        self.assertEqual(select(text),['0','2'])
        self.assertEqual(select(text,'GPU-c,0'),['GPU-c','0'])
        for mask in ['1','3','0,GPU-a','']:
            with self.assertRaises(ValueError):select(text,mask)
        with self.assertRaises(ValueError):select('0, GPU-b, NVIDIA H100\n')

if __name__=='__main__':unittest.main(verbosity=2)
