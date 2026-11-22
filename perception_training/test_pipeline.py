"""Check actual-data isolation, input semantics, set invariance, and exact resume."""
from pathlib import Path
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from data import load_data,grouped_split,make_views
from model import FeelingTripleEncoder,selected_features,ACTIONS

ROOT=Path(__file__).resolve().parent


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows,cls.metadata=load_data(ROOT/'data/complete_candidates_final_20261116.jsonl.gz',ROOT/'data/complete_candidates_final_20261116.metadata.json')

    def test_group_split_and_no_target_features(self):
        sets,split=grouped_split(self.rows)
        self.assertEqual([len(sets[k]) for k in ('train','validation','test')],[2160,720,720])
        self.assertEqual([len(split[k]['base_powder_ids']) for k in split],[720,240,240])
        for key in ('powder_ids','base_powder_ids','source_group_ids'):
            all_ids=[x for v in split.values() for x in v[key]]
            self.assertEqual(len(all_ids),len(set(all_ids)))
        changed=copy.deepcopy(self.rows[:8])
        for r in changed:r.targets[:]=0;r.powder_id='changed'
        a,y=make_views(self.rows[:8],np.random.default_rng(7),2)
        b,yy=make_views(changed,np.random.default_rng(7),2)
        np.testing.assert_array_equal(a,b);self.assertFalse(np.array_equal(y,yy))

    def test_view_repeats_and_inference_normalization(self):
        rows=copy.deepcopy(self.rows[:4])
        for r in rows:
            for repeat in range(3):r.observations[:,repeat,3]=repeat*.3
        v,_=make_views(rows,np.random.default_rng(4),2)
        self.assertEqual(v.shape,(4,2,5,4));self.assertTrue(np.all(v[:,0,:,3]!=v[:,1,:,3]))
        obs=[dict(incline_deg=a,shake_mm=8,shake_speed_factor=s,retention_ratio=.7) for s,a in ACTIONS]
        features=selected_features(obs)
        np.testing.assert_allclose(features[0],[0,6/14,0,.7])
        np.testing.assert_allclose(features[-1],[10/30,6/14,1/3,.7])
        np.testing.assert_allclose(selected_features(features),features)
        with self.assertRaises(ValueError):selected_features(obs[:-1]+[obs[0]])

    def test_permutation_and_safe_checkpoint(self):
        model=FeelingTripleEncoder(hidden_dim=16).eval()
        c,_=make_views(self.rows[:3],np.random.default_rng(2),1)
        x=torch.from_numpy(c[:,0]);a=model(x);b=model(x[:,[4,2,0,3,1]])
        torch.testing.assert_close(a['physical'],b['physical'],atol=2e-6,rtol=1e-6)
        self.assertEqual(a['latent'].shape,(3,16));self.assertEqual(a['physical'].shape,(3,3))
        model.train();model(x)['normalized'].sum().backward()
        self.assertTrue(all(any(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()) for head in model.heads))

    def test_exact_resume_including_history_and_test_isolation(self):
        verification=ROOT/'verification'
        verification.mkdir(exist_ok=True)
        assert verification.resolve().parent==ROOT.resolve()
        with tempfile.TemporaryDirectory(prefix='feeling_resume_',dir=verification) as tmp:
            tmp=Path(tmp)
            common=[sys.executable,str(ROOT/'train.py'),'--epochs','2','--hidden-dim','16','--batch-size','256',
                    '--eval-draws','1','--threads','1','--device','cpu']
            def run(out,extra=()):
                r=subprocess.run(common+['--output-dir',str(out)]+list(extra),capture_output=True,text=True,timeout=180)
                self.assertEqual(r.returncode,0,r.stderr+'\n'+r.stdout[-2000:])
                return r
            direct=tmp/'direct';resumed=tmp/'resumed'
            run(direct);run(resumed,['--stop-after-epoch','1'])
            self.assertFalse((resumed/'evaluation.json').exists())
            self.assertFalse((resumed/'completion.json').exists())
            # Emulate history being cut after an atomic checkpoint was already written.
            (resumed/'history.jsonl').write_text('{incomplete json',encoding='utf-8')
            run(resumed)
            a=torch.load(direct/'last.pt',map_location='cpu',weights_only=True)
            b=torch.load(resumed/'last.pt',map_location='cpu',weights_only=True)
            for k in a['model_state']:torch.testing.assert_close(a['model_state'][k],b['model_state'][k],rtol=0,atol=0)
            self.assertEqual(a['numpy_rng_state'],b['numpy_rng_state'])
            self.assertEqual(a['best_score'],b['best_score'])
            self.assertEqual([json.loads(l)['epoch'] for l in (resumed/'history.jsonl').read_text().splitlines()],[1,2])
            report=json.loads((resumed/'evaluation.json').read_text())
            self.assertEqual(report['test']['base_powders'],240)
            self.assertIn('powder_dynamic_friction',report['test']['metrics'])
            self.assertIn('already_complete',run(resumed).stdout)


if __name__=='__main__':unittest.main(verbosity=2)
