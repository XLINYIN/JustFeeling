import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'weighing')]
from sac_agent import SACConfig, PowderSACAgent
from hybrid_actor import HybridActor
from experiment_config import load_experiment_config, make_sac_config
from environment.action_protocol import decode_powder_action, action_history
from perception_adapter import EpisodeLatentProvider
from powder_catalog import load_catalog
torch.set_num_threads(2)

class HybridTests(unittest.TestCase):
    def agent(self):
        return PowderSACAgent(SACConfig(observation_dim=23, actor_hidden_dims=(32,32),
            critic_hidden_dims=(32,32), replay_capacity=100, batch_size=8,
            training_protocol={'test':'hybrid_v1'}),'cpu',seed=37)

    def test_action_support_and_rejection(self):
        actor=HybridActor(23,2,(32,32))
        for action in actor.sample(torch.randn(1000,23)).action.detach().numpy():
            p=decode_powder_action(action)
            self.assertEqual(p.shake_distance_m,.008)
            lo,hi=(0,15) if action[0]==0 else (0,10)
            self.assertTrue(lo<=p.shake_incline_degrees<=hi)
            self.assertEqual(p.shake_speed_factor,.1 if action[0]==0 else .15)
        for bad in ([.3,.5],[0,-.1],[1,1.1],[0,float('nan')],[0,.2,.3]):
            with self.assertRaises(ValueError): decode_powder_action(bad)
        self.assertNotEqual(action_history([0,.5]),action_history([1,.5]))
        obs=torch.randn(10,23)
        self.assertTrue(torch.equal(actor.sample(obs,deterministic=True).action,actor.sample(obs,deterministic=True).action))

    def test_exact_mode_expectation_and_gradients(self):
        agent=self.agent()
        class AnalyticQ(torch.nn.Module):
            def forward(self,obs,act):
                q=(3*act[:,0]+act[:,1])[:,None]
                return q,q+1
        agent.target_critic=AnalyticQ();obs=torch.randn(11,23)
        state=torch.get_rng_state()
        p,lp,a,lu=agent.actor.branches(obs)
        expected=(p*(3*a[:,:,0]+a[:,:,1]-.2*lu-.02*lp)).sum(-1,keepdim=True)
        torch.set_rng_state(state)
        torch.testing.assert_close(agent.soft_value(obs),expected)
        agent.critic=AnalyticQ()
        loss,*_=agent.actor_objective(obs);loss.backward()
        for head in [agent.actor.speed_head,*agent.actor.angle_heads]:
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in head.parameters()),0.)
        # Equal probabilities give log(2) categorical entropy, not a Gaussian speed entropy.
        agent.actor.speed_head.weight.data.zero_();agent.actor.speed_head.bias.data.zero_()
        p,lp,_,_=agent.actor.branches(obs)
        torch.testing.assert_close(-(p*lp).sum(-1),torch.full((11,),np.log(2.),dtype=torch.float32))

    def test_update_checkpoint_exact_cpu_resume(self):
        a=self.agent();rng=np.random.default_rng(9)
        for i in range(32):
            o=rng.normal(size=23).astype('float32');ac=a.act(o)
            a.replay.add(o,ac,float(rng.normal()),o+.01,i%3==0)
        a.environment_steps=32;a.training_state={'curriculum_stage':1,'cursor':12}
        a.update()
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as tmp:
            path=Path(tmp)/'state.pt';a.save(path)
            expected=a.update();weights=copy.deepcopy(a.actor.state_dict());next_action=a.act(np.zeros(23))
            b=self.agent();b.load(path);actual=b.update()
            self.assertEqual(expected,actual)
            for k,v in weights.items():self.assertTrue(torch.equal(v,b.actor.state_dict()[k]))
            np.testing.assert_array_equal(next_action,b.act(np.zeros(23)))
            self.assertEqual(b.training_state,a.training_state)
            b.save(path);self.assertTrue(path.with_name('state.pt.prev').exists())
            wrong=self.agent();wrong.config.alpha_discrete=.2
            with self.assertRaises(ValueError):wrong.load(path)

    def test_dataset_and_frozen_encoder_contract(self):
        c=load_experiment_config(ROOT/'configs/latent_observation.json')
        conf=make_sac_config(c);self.assertEqual(conf.action_dim,2)
        provider=EpisodeLatentProvider(c['probe_records'],c['perception_checkpoint'])
        catalog=load_catalog(c['catalog'],min_aor_deg=25,max_aor_deg=40)
        self.assertEqual(len(catalog),3600)
        self.assertEqual(set(provider.records),{r.candidate_key for r in catalog})
        for row in catalog[::200]:
            # All physical coefficients, including seed and numerical mass scale, preserved.
            source=provider.records[row.candidate_key]['parameter_overrides']
            for k,v in source.items():self.assertEqual(row.to_env_overrides()[k],v)
            prediction=provider.for_powder(row.candidate_key)
            self.assertEqual(prediction.history_count,5)
            self.assertEqual(prediction.z.shape,(16,))
        self.assertFalse(any(p.requires_grad for p in provider.encoder.parameters()))

if __name__=='__main__':unittest.main(verbosity=2)
