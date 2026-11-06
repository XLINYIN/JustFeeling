import ast,json,sys,tempfile,unittest
from pathlib import Path
from collections import deque
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'weighing'))
from sac_agent import SACConfig,PowderSACAgent
from stage_best import StageBest

class FixedAlphaTests(unittest.TestCase):
    def test_both_update_paths_keep_alpha_fixed_and_resume(self):
        cfg=SACConfig(observation_dim=23,action_dim=3,actor_hidden_dims=(8,),critic_hidden_dims=(8,),replay_capacity=16,batch_size=4,fixed_alpha=.2,training_protocol={'test':1})
        agent=PowderSACAgent(cfg,'cpu',seed=9)
        for i in range(8):agent.replay.add(np.full(23,i/10,dtype=np.float32),[.2,.3,.4],float(i),np.zeros(23,dtype=np.float32),i%2==0)
        tree=ast.parse((ROOT/'weighing/multi_gpu_parallel_worker.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_central_update')
        scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'central','exec'),scope)
        before=next(agent.actor.parameters()).detach().clone()
        for update in [agent.update,lambda:scope['_central_update'](agent)]:
            for _ in range(3):
                metrics=update();self.assertAlmostEqual(metrics['alpha'],.2,places=6);self.assertEqual(metrics['alpha_loss'],0)
        self.assertFalse(torch.equal(before,next(agent.actor.parameters())))
        self.assertFalse(agent.alpha_optimizer.state)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cp.pt';agent.training_state={'stage_best_records':{'0':{'mean_error':.03}}};agent.save(p)
            restored=PowderSACAgent(cfg,'cpu');restored.load(p)
            self.assertEqual(restored.gradient_steps,6);self.assertEqual(len(restored.replay),8)
            self.assertEqual(restored.training_state,agent.training_state)
            self.assertAlmostEqual(restored.update()['alpha'],.2,places=6)

    def test_best_requires_full_window_and_survives_resume(self):
        tracker=StageBest();self.assertIsNone(tracker.observe(0,[.1]*199,200,.02))
        tracker.observe(0,[.1]*200,200,.02)
        resumed=StageBest(json.loads(json.dumps(tracker.records)))
        self.assertIsNone(resumed.observe(0,[.2]*200,200,.02))
        self.assertIsNotNone(resumed.observe(0,[.09]*200,200,.02))
        self.assertIsNotNone(resumed.observe(1,[.2]*200,200,.02))

if __name__=='__main__':unittest.main()
