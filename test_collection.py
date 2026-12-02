"""Data-contract, checkpoint, GPU-selection and shared-queue checks (no Isaac required)."""
import copy
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from protocol import *
from collect import read_chunks, jobs_for, status
from gpu_selection import select_5090

def example_chunk(rows, step, digest):
    records=[]
    for row in rows:
        record=dict(powder_id=row['powder_id'],manifest_row_sha256=fingerprint(row),**step,
            refill_seed=refill_seed(row,step['repeat_index']),mass_before_kg=.002,mass_after_kg=.001,
            retention_ratio_raw=.5,retention_ratio=.5,valid=True,mass_increase_anomaly=False,
            normalized_record=[step['incline_deg']/30.,6/14.,(step['shake_speed_factor']-.1)/.15,.5],
            stages=[dict(stage=name,completed=True,mass_kg=.001,amplitude=amp,speed_factor=speed,
                         settle_time_s=PROTOCOL['settle_time_s_by_stage'][name])
                    for name,amp,speed in [('incline',float(step['incline_deg']),.15),
                        ('shake',-.008,step['shake_speed_factor']),('restore',-3.,.15)]])
        records.append(record)
    return dict(contract_sha256=digest,step_id=step['step_id'],records=records)

class CollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full_manifest = (ROOT/'inputs/selection_summary.json').exists()
        cls.rows = load_manifest(smoke=not cls.full_manifest)

    def test_exact_grid_and_budget(self):
        self.assertEqual([(s['shake_speed_factor'],s['incline_deg']) for s in ACTIONS],
                         [(.1,5),(.1,10),(.1,15),(.15,5),(.15,10),(.15,15)])
        if not self.full_manifest:
            contract=make_contract(self.rows,3,smoke=True)
            self.assertEqual(len(self.rows)*len(contract['steps']),54)
            self.assertEqual(len({r['base_powder_id'] for r in self.rows}),1)
            return
        self.assertEqual(len(self.rows)*len(STEPS),108000)
        self.assertEqual(Counter(r['aor_bin_deg'] for r in self.rows),{f'{lo}-{lo+5}':1200 for lo in (20,25,30,35,40)})
        self.assertEqual(len({r['base_powder_id'] for r in self.rows}),2000)
        self.assertEqual(len({tuple(r['parameter_overrides'][k] if k!='dynamic_static_ratio' else r[k] for k in PARAM_RANGES) for r in self.rows}),2000)

    def test_friction_bands_and_common_seeds(self):
        for i in range(0,len(self.rows),3):
            group=self.rows[i:i+3]
            self.assertEqual({r['friction_band'] for r in group},{0,1,2})
            self.assertEqual(len({r['base_powder_id'] for r in group}),1)
            self.assertEqual(len({r['parameter_overrides']['shape_seed'] for r in group}),1)
            self.assertEqual(len({refill_seed(r,0) for r in group}),1)
            for r in group:
                p=r['parameter_overrides']; lo,hi=r['friction_interval']; mu=p['contact_surface_static_friction']
                self.assertGreaterEqual(mu,.15); self.assertTrue(lo<=mu<=hi)
                self.assertAlmostEqual(r['friction_conditional_range'][1],.30+.25*p['static_friction'])
                self.assertAlmostEqual(p['contact_surface_dynamic_friction'],mu*r['dynamic_static_ratio'])
                self.assertEqual(len({refill_seed(r,k) for k in range(3)}),3)

    def test_directions_same_jobs_and_no_lost_rows(self):
        forward=jobs_for(self.rows,12); reverse=list(reversed(forward))
        self.assertEqual(len(forward),math.ceil(len(self.rows)/12))
        self.assertEqual(forward[0],reverse[-1])
        self.assertEqual({r['powder_id'] for _,part in forward for r in part}, {r['powder_id'] for r in self.rows})

    def test_resume_validates_data_and_keeps_only_committed(self):
        rows=self.rows[:12]; c=make_contract(rows,12); digest=fingerprint(c)
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='_test_') as d:
            job=Path(d)/'jobs/batch_0000'
            chunk=example_chunk(rows,STEPS[0],digest)
            write_json(job/'checkpoints'/(STEPS[0]['step_id']+'.json'),chunk)
            write_json(job/'attempts/interrupted/uncommitted.json',example_chunk(rows,STEPS[1],digest))
            self.assertEqual(len(read_chunks(job,rows,digest,STEPS)),1)
            s=status(Path(d),c,rows)
            self.assertEqual(s['completed_trials'],len(rows))
            broken=copy.deepcopy(chunk); broken['records'][0]['mass_after_kg']=.0001
            with self.assertRaises(ValueError): validate_chunk(broken,rows,digest)
            broken=copy.deepcopy(chunk); broken['records'][0]['refill_seed']+=1
            with self.assertRaises(ValueError): validate_chunk(broken,rows,digest)
            changed=copy.deepcopy(rows); changed[0]['parameter_overrides']['static_friction']+=.01
            with self.assertRaises(ValueError): validate_chunk(chunk,changed,digest)
            with self.assertRaises(ValueError): validate_chunk(chunk,rows,'wrong')

    def test_anomaly_not_silently_accepted_as_valid(self):
        rows=self.rows[:1]; chunk=example_chunk(rows,STEPS[0],'test')
        r=chunk['records'][0]; r['mass_after_kg']=.0021; r['retention_ratio_raw']=1.05
        r['retention_ratio']=1.; r['normalized_record'][-1]=1.; r['stages'][-1]['mass_kg']=.0021
        with self.assertRaises(ValueError): validate_chunk(chunk,rows,'test')
        r['valid']=False; r['mass_increase_anomaly']=True
        validate_chunk(chunk,rows,'test')

    def test_visible_5090_only(self):
        inv='0, NVIDIA GeForce RTX 5090, GPU-aaa\n1, NVIDIA H100, GPU-bbb\n2, NVIDIA GeForce RTX 5090, GPU-ccc\n'
        self.assertEqual([x['index'] for x in select_5090(inv)],['0','2'])
        self.assertEqual([x['index'] for x in select_5090(inv,'2,0','0')],['0'])
        with self.assertRaises(RuntimeError): select_5090(inv,'1')
        with self.assertRaises(ValueError): select_5090(inv,'0','2')
        with self.assertRaises(ValueError): select_5090(inv,'0,0')

    @unittest.skipUnless(__import__('os').name=='posix','Linux flock')
    def test_claim_lock(self):
        from collect import lock
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='_test_') as d:
            p=Path(d)/'claim.lock'; a=lock(p)
            self.assertIsNotNone(a); self.assertIsNone(lock(p))
            a.close(); b=lock(p); self.assertIsNotNone(b); b.close()

    @unittest.skipUnless(__import__('os').name=='posix','Linux shared-queue integration')
    def test_eight_workers_direction_switch_and_resume(self):
        import collect
        # Real scheduler and flock, synthetic physics: verify concurrent ownership,
        # committed-step resume, and unchanged results when switching direction.
        rows=[dict(self.rows[i % len(self.rows)],powder_id=f'queue-fixture-{i}') for i in range(120)]
        guard=threading.Lock(); barrier=threading.Barrier(8,timeout=20)
        active=set(); seen=set(); peaks=[]; events=[]
        def fake_execute(job,part,contract,child_python,gpu,held_locks,step_limit=0):
            with guard:
                self.assertNotIn(job.name,active)
                active.add(job.name); peaks.append(len(active))
            try:
                if step_limit: barrier.wait()
                digest=fingerprint(contract)
                previous=read_chunks(job,part,digest,contract['steps'])
                remaining=[s for s in contract['steps'] if s['step_id'] not in previous]
                if step_limit: remaining=remaining[:step_limit]
                for step in remaining:
                    key=(job.name,step['step_id'])
                    with guard:
                        self.assertNotIn(key,seen); seen.add(key)
                    write_json(job/'checkpoints'/(step['step_id']+'.json'),example_chunk(part,step,digest))
            finally:
                with guard: active.remove(job.name)
        with tempfile.TemporaryDirectory(dir=ROOT,prefix='_test_') as directory:
            output=Path(directory)/'collection'
            common=['collect.py','--output',str(output),'--envs-per-worker','12','--workers-per-gpu','8']
            gpu=dict(index='0',name='NVIDIA GeForce RTX 5090',uuid='GPU-test')
            collect.STOP.clear()
            with patch.object(collect,'load_manifest',return_value=rows), \
                 patch.object(collect,'discover_5090',return_value=[gpu]), \
                 patch.object(collect,'execute',side_effect=fake_execute), \
                 patch.object(collect,'emit',side_effect=lambda event,**kw:events.append((event,kw))):
                with patch('sys.argv',common+['--direction','forward','--step-limit','1','--max-batches','1']):
                    collect.main()
                contract=json.loads((output/'contract.json').read_text())
                self.assertEqual(status(output,contract,rows)['completed_trials'],96)
                self.assertEqual(max(peaks),8)
                with patch('sys.argv',common+['--direction','reverse']): collect.main()
                self.assertEqual(status(output,contract,rows)['completed_trials'],2160)
                self.assertEqual(len(seen),180)
                calls=len(seen)
                with patch('sys.argv',common+['--direction','forward']): collect.main()
                self.assertEqual(len(seen),calls)
                self.assertEqual(json.loads((output/'completion.json').read_text())['status'],'complete')
                start=[kw for event,kw in events if event=='start'][0]
                self.assertEqual((start['total_workers'],start['total_environments']),(8,96))
        collect.STOP.clear()

if __name__=='__main__': unittest.main()
