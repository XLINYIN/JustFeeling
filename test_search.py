"""No Isaac launch: exercise real batch parameter application and resume guards."""
import ast
import copy
import json
import math
from pathlib import Path
import tempfile
import time
from datetime import datetime, timezone
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from typing import Any

import launch_search as launcher
from prepare_search import ROOT, POWDER_NAMES, prepare, read, select_side, transform
import sys
sys.path.insert(0,str(ROOT/'engine'))
from contact_friction import WALL_PARAMETER, PAIR_PROTOCOL, resolve_contact_friction
from adaptive_apparatus import resolve_apparatus, resolve_visualization


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=read(ROOT/'search_config.json')
        cls.old=[json.loads(s) for s in (ROOT/'reference/original_plan.jsonl').read_text().splitlines()]
        cls.rows=[transform(r,cls.config['paired_search']) for r in cls.old]

    def test_all_20000_keep_powder_fraction_seed_and_recount_2000_grains(self):
        self.assertEqual(len(self.rows),20000)
        self.assertEqual(len({r['candidate_key'] for r in self.rows}),20000)
        for old,new in zip(self.old,self.rows):
            restored=copy.deepcopy(new)
            self.assertEqual(restored.pop('reference_candidate_key'),old['candidate_key'])
            restored['protocol_version']=restored.pop('reference_protocol_version')
            restored['candidate_key']=old['candidate_key']
            self.assertEqual(restored.pop('particle_count'),2000)
            expected=restored['expected_shape_counts']
            t=round(2000*old['trimer_fraction'])
            self.assertEqual(expected,dict(sphere=2000-t,triangle_trimer=t,rigid_grains=2000,collider_spheres=2000+2*t))
            restored['expected_shape_counts']=old['expected_shape_counts']
            self.assertEqual(restored['parameters'].pop('measurement_plate_static_friction'),4.)
            self.assertEqual(restored['parameters'].pop('apparatus_static_friction'),.1)
            self.assertEqual(restored,old)
            params=dict(new['parameters'],dynamic_friction=new['parameters']['static_friction']*new['parameters']['dynamic_static_ratio'])
            cf=resolve_contact_friction(params)
            for material,target in [('apparatus_material',.1),('measurement_plate_material',4.)]:
                self.assertTrue(math.isclose(cf['particle_material']['static_friction']*cf[material]['static_friction'],target))
                self.assertTrue(math.isclose(cf['particle_material']['dynamic_friction']*cf[material]['dynamic_friction'],target*params['dynamic_static_ratio']))

    def test_real_batch_applies_fixed_surfaces_across_rows(self):
        tree=ast.parse((ROOT/'engine/run_rigid_aor.py').read_text(encoding='utf-8'))
        names={'_effective_parameters','_effective_config','_run_batch'}
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        args=SimpleNamespace(batch_plan=Path('unused'),batch_shard_count=4,batch_shard_index=1,
            max_candidates=5,max_hours=None,measurement_plate_static_friction=4.,apparatus_static_friction=.1,
            lobe_radius_scale=None,lobe_center_separation_scale=None,physics_frequency_hz=None,minimum_released_fraction=.75)
        captured=[]
        def run(config,params):
            captured.append(copy.deepcopy(params))
            t=int(round(params['particle_count']*params['trimer_fraction']))
            return dict(shape_counts=dict(sphere=params['particle_count']-t,triangle_trimer=t))
        namespace=dict(Any=Any,Path=Path,time=time,math=math,sys=sys,datetime=datetime,timezone=timezone,traceback=traceback,args_cli=args,
            WALL_PARAMETER=WALL_PARAMETER,PAIR_PROTOCOL=PAIR_PROTOCOL,resolve_contact_friction=resolve_contact_friction,
            resolve_apparatus=resolve_apparatus,resolve_visualization=resolve_visualization,
            _load_batch_plan=lambda path:self.rows,_validate=lambda config,params:None,run=run,
            _write_json_atomic=lambda *args:None,_append_jsonl=lambda *args:None)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'real_batch_offline','exec'),namespace)
        with tempfile.TemporaryDirectory() as tmp:
            args.batch_output_dir=Path(tmp)
            summary=namespace['_run_batch'](self.config)
        self.assertEqual(summary['errors_this_run'],0)
        self.assertEqual(len(captured),5)
        for params,row in zip(captured,self.rows[1::4][:5]):
            self.assertEqual(params['particle_count'],2000)
            for name,value in row['parameters'].items():
                self.assertEqual(params[name],value)
            self.assertEqual(params['trimer_fraction'],row['trimer_fraction'])

    def test_generated_input_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,out=prepare(tmp)
            prepare(tmp)
            (out/'plan.jsonl').write_text('tampered\n')
            with self.assertRaises(RuntimeError):
                prepare(tmp)

    def test_gpu_visibility_and_disabled_mask(self):
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'3,7'},clear=True), patch('launch_search.subprocess.run',return_value=SimpleNamespace(stdout='{"count":2}\n')):
            self.assertEqual(launcher.visible_gpus(),['3','7'])
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'-1'},clear=True):
            with self.assertRaises(RuntimeError):launcher.visible_gpus()
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'0,0'},clear=True):
            with self.assertRaises(RuntimeError):launcher.visible_gpus()

    def test_foreign_results_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'results/shard_0/candidates'
            p.mkdir(parents=True)
            (p/'old_key.json').write_text('{}')
            with self.assertRaises(RuntimeError):
                launcher.completed_results(Path(tmp),self.rows,4)

    def test_plate_cli_is_always_present(self):
        command=launcher.command_for(Path('/tmp/test'),0,4)
        self.assertEqual(command[command.index('--measurement-plate-static-friction')+1],'4')
        self.assertEqual(command[command.index('--rolling-inertia-mode')+1],'legacy_sphere')

    def test_each_direction_covers_full_20000_in_opposite_order(self):
        forward=select_side(self.rows,'forward')
        reverse=select_side(self.rows,'reverse')
        self.assertEqual(len(forward),20000)
        self.assertEqual(len(reverse),20000)
        self.assertEqual(forward,self.rows)
        self.assertEqual(list(reversed(reverse)),self.rows)
        self.assertEqual({r['candidate_key'] for r in forward},{r['candidate_key'] for r in reverse})
        self.assertEqual(reverse[0],self.rows[-1])

    def test_independent_side_outputs_and_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,f,fp=prepare(tmp,'forward')
            _,r,rp=prepare(tmp,'reverse')
            self.assertNotEqual(fp,rp)
            for rows,shards in ((f,4),(r,8)):
                selected=[row['candidate_key'] for s in range(shards) for row in rows[s::shards]]
                self.assertEqual(len(selected),20000)
                self.assertEqual(len(set(selected)),20000)


if __name__=='__main__':
    unittest.main()
