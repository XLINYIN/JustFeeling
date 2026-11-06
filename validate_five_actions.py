"""Foreground physics + SAC check of the five-action task; never starts training."""
import argparse,json,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'weighing'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p);args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
app=AppLauncher(args).app

def main():
    import numpy as np
    import torch
    from environment.physics_env import PowderWeighingEnvCfg,ParallelPowderWeighingDirectEnv
    from experiment_config import load_experiment_config,apply_task_config,make_sac_config
    from perception_adapter import EpisodeLatentProvider
    from ratio_observation import RatioObservationBuilder
    from powder_catalog import load_catalog
    from sac_agent import PowderSACAgent
    config=load_experiment_config(ROOT/'configs/latent_observation.json')
    rows=sorted(load_catalog(config['catalog'],min_aor_deg=25,max_aor_deg=45),key=lambda r:r.contact_surface_static_friction)[-2:]
    provider=EpisodeLatentProvider(config['probe_records'],config['perception_checkpoint'])
    z=np.stack([provider.for_powder(r.candidate_key).z for r in rows])
    cfg=PowderWeighingEnvCfg();cfg.scene.num_envs=2;cfg.sim.device=args.device
    cfg.episode_length_s=.001 # Prove task is NOT stopped by the old simulation-time flag.
    cfg.enable_ground_plane=False;cfg.auto_prepare_resets=False
    cfg.powder_parameter_overrides_by_env=tuple(r.to_env_overrides() for r in rows)
    apply_task_config(cfg,config)
    env=ParallelPowderWeighingDirectEnv(cfg)
    try:
        audits=[env.get_contact_friction_parameters(i) for i in range(2)]
        raw,_=env.reset_independent_refill([2026110101,2026110102])
        env._target_masses_kg[:]=env._reward_initial_mass_kg.cpu().numpy()*.2
        env._cached_policy_observation=None
        builder=RatioObservationBuilder()
        obs=builder(env._get_observations()['policy'].cpu().numpy(),z)
        sc=make_sac_config(config);sc.replay_capacity=32;sc.batch_size=4
        agent=PowderSACAgent(sc,'cpu',seed=42)
        actions=[]
        for n in range(1,6):
            assert obs.shape==(2,23) and np.allclose(obs[:,-1],n/5)
            assert agent.act(obs).shape==(2,3)
            action=torch.zeros((2,3),device=env.device) # minimum shake, level incline
            raw,reward,done,truncated,extra=env.step(action)
            stages=extra['composite_action']['stages']
            assert [s['kind'] for s in stages]==['incline','shake','incline','roll']
            assert stages[-1]['amplitudes']==[5.,5.] and stages[-1]['speed_factors']==[.15,.15]
            outcome=extra['task_outcome'];assert outcome['action_count']==[n,n]
            assert done.cpu().tolist()==[n==5,n==5] and not truncated.any()
            assert outcome['action_limit_reached']==[n==5,n==5]
            assert torch.isfinite(reward).all()
            mass_drop=(np.array(outcome['mass_before_kg'])-np.array(outcome['mass_on_spoon_kg']))/np.array(outcome['initial_mass_kg'])
            expected_penalty=-2.*np.maximum(0.,mass_drop-.2)
            np.testing.assert_allclose(outcome['reward_step_drop_penalty'],expected_penalty,atol=1.e-6)
            np.testing.assert_allclose(outcome['reward_total'],np.array(outcome['reward_progress'])+np.array(outcome['reward_terminal'])+expected_penalty,atol=1.e-6)
            nxt=builder(extra['terminal_observation'].cpu().numpy(),z)
            expected_drop=(np.array(outcome['mass_before_kg'])-np.array(outcome['mass_on_spoon_kg']))/np.array(outcome['initial_mass_kg'])
            assert np.allclose(nxt[:,2],expected_drop,atol=1.e-6)
            agent.replay.add_batch(obs,action.cpu().numpy(),reward.cpu().numpy(),nxt,done.cpu().numpy())
            obs=nxt;actions.append({'action_index':n,'outcome':outcome,'stages':stages})
            print(json.dumps({'event':'five_action_step_passed','action_index':n,'done':done.cpu().tolist()}),flush=True)
        metrics=agent.update();assert all(np.isfinite(x) for x in metrics.values())
        path=args.output/'learner_check.pt';agent.save(path,include_replay=True)
        restored=PowderSACAgent(sc,'cpu',seed=99);restored.load(path)
        assert len(restored.replay)==10
        np.testing.assert_allclose(agent.act(obs,deterministic=True),restored.act(obs,deterministic=True))
        path.unlink() # Disposable test checkpoint, never mixed into the real run.
        reset,_=env.reset_independent_refill([2026110111,2026110112])
        assert np.allclose(reset['policy'].cpu().numpy()[:,-1],.2)
        (args.output/'result.json').write_text(json.dumps({'status':'passed','schema_version':7,'actions':actions,'material_audits':audits,'learner_update':metrics,'checkpoint_restore':'passed','reset_action_index':.2},indent=2))
    finally:env.close()
try:main()
except BaseException:
    (args.output/'failure.json').write_text(json.dumps({'traceback':traceback.format_exc()}));raise
finally:app.close()
