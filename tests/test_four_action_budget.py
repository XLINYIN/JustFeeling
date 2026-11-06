"""Exercise the actual environment lifecycle and the learner's new contract."""
import unittest
import tempfile
from pathlib import Path
import sys
import numpy as np
import torch
from test_initial_mass_reward import environment
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'weighing'))
from ratio_observation import RatioObservationBuilder, torch_ratio_observation
from experiment_config import load_experiment_config, make_sac_config
from sac_agent import PowderSACAgent

class FiveActionBudgetTests(unittest.TestCase):
    def install_macro(self, env, final_masses=(90.,40.)):
        calls=[]
        def macro(kind, amplitudes, speeds, *, settle_time_s, evaluate):
            calls.append((kind,evaluate))
            env._defer_macro_evaluation=not evaluate
            env.episode_length_buf[:]=100000  # 50 s must no longer terminate tasks.
            if evaluate:
                env.metrics.mass_on_spoon_kg.copy_(torch.tensor(final_masses))
            terminated,truncated=env._get_dones()
            if evaluate:
                reward=env._compute_custom_reward(env.metrics)
            else:
                self.assertFalse(terminated.any()|truncated.any())
                reward=torch.zeros(2)
            return env._get_observations(),reward,terminated,truncated,{
                'macro_action':{'internal_env_steps':1,'simulated_time_s':.01}}
        env.step_macro=macro
        return calls

    def test_five_complete_actions_then_terminal_and_no_sixth(self):
        env=environment();calls=self.install_macro(env)
        for n in range(1,6):
            torch.testing.assert_close(env._get_observations()['policy'][:,-1],torch.full((2,),n/5))
            obs,reward,done,truncated,extra=env.step(torch.full((2,3),.5))
            self.assertEqual(extra['task_outcome']['action_count'],[n,n])
            self.assertEqual(done.tolist(),[n==5,n==5])
            self.assertFalse(truncated.any())
            self.assertEqual(extra['task_outcome']['action_limit_reached'],[n==5,n==5])
            self.assertEqual(calls[-4:],[('incline',False),('shake',False),('incline',False),('roll',True)])
            self.assertGreaterEqual(float(extra['terminal_observation'][0,2]),0.)
        self.assertEqual(extra['task_outcome']['reward_terminal'],[-22.,-22.])
        with self.assertRaises(RuntimeError):env.step(torch.zeros((2,3)))
        env._reset_idx([0]);self.assertEqual(env._episode_action_count.tolist(),[0,5])
        self.assertAlmostEqual(float(env._get_observations()['policy'][0,-1]),.2)

    def test_success_and_overshoot_take_priority_on_fifth(self):
        env=environment();env._episode_action_count[:]=4
        self.install_macro(env,final_masses=(51.,10.))
        _,_,done,truncated,extra=env.step(torch.full((2,3),.5))
        self.assertTrue(done.all());self.assertFalse(truncated.any())
        self.assertEqual(extra['task_outcome']['success'],[True,False])
        self.assertEqual(extra['task_outcome']['overshoot'],[False,True])
        self.assertEqual(extra['task_outcome']['action_limit_reached'],[False,False])

    def test_observation_numpy_torch_and_probe_count_independence(self):
        builder=RatioObservationBuilder()
        for n in range(1,6):
            raw=np.array([.8,.4,.2,.5,.1,.2,.3,n/5],dtype=np.float32)
            z=np.arange(16,dtype=np.float32)
            obs=builder(raw,z,history_count=6)
            self.assertEqual(obs.shape,(23,));self.assertAlmostEqual(float(obs[-1]),n/5)
            np.testing.assert_array_equal(obs[6:22],z)
            np.testing.assert_array_equal(obs,builder(raw,z,history_count=15))
            np.testing.assert_array_equal(obs,torch_ratio_observation(torch.tensor(raw),torch.tensor(z)).numpy())

    def test_real_sac_update_and_checkpoint_restore(self):
        torch.set_num_threads(2)
        config=make_sac_config(load_experiment_config(ROOT/'configs/latent_observation.json'))
        self.assertEqual((config.observation_dim,config.action_dim,config.target_entropy),(23,3,-3.))
        config.actor_hidden_dims=(16,);config.critic_hidden_dims=(16,);config.replay_capacity=16;config.batch_size=4
        agent=PowderSACAgent(config,'cpu',seed=42)
        env=environment();builder=RatioObservationBuilder();self.install_macro(env)
        obs=builder(env._get_observations()['policy'].numpy(),np.zeros((2,16),dtype=np.float32))
        for n in range(5):
            action=agent.act(obs);self.assertEqual(action.shape,(2,3))
            raw,reward,done,_,extra=env.step(torch.tensor(action))
            next_obs=builder(extra['terminal_observation'].numpy(),np.zeros((2,16),dtype=np.float32))
            agent.replay.add_batch(obs,action,reward.numpy(),next_obs,done.numpy())
            obs=next_obs
        metrics=agent.update();self.assertTrue(all(np.isfinite(x) for x in metrics.values()))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.pt';agent.save(p,include_replay=True)
            restored=PowderSACAgent(config,'cpu',seed=99);restored.load(p)
            self.assertEqual(len(restored.replay),10)
            np.testing.assert_allclose(agent.act(obs,deterministic=True),restored.act(obs,deterministic=True))
