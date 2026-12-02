"""Preflight and optional explicit migration into the requested sampler run directory."""
import argparse,copy,json,os
import torch
from pathlib import Path
from experiment_config import load_experiment_config,make_sac_config
from sac_agent import PowderSACAgent

def prepare(config_path,world_size):
    config=load_experiment_config(config_path)
    distributed = config['distributed']
    workers = distributed['workers_per_gpu']
    if (workers not in (4, 6) or distributed['num_envs_per_worker'] not in (12, 16)
            or distributed['communication_backend'] != 'gloo_cpu'
            or world_size < workers or world_size % workers):
        raise ValueError('Expected 4 or 6 samplers per GPU, 12 or 16 environments per sampler, and CPU Gloo')
    topology={'samplers':int(world_size),'envs_per_sampler':int(config['distributed']['num_envs_per_worker'])}
    destination=Path(config['training']['checkpoint'])
    if destination.exists() or destination.with_name(destination.name+'.prev').exists():
        return dict(mode='resume_current',checkpoint=str(destination),topology=topology)
    logdir=Path(config['training']['log_dir'])
    if any(logdir.glob('progress_rank*.json')):
        raise RuntimeError('Progress exists without a complete checkpoint; inspect run before restarting')
    source_setting=config.get('bootstrap_checkpoint')
    if not source_setting:return dict(mode='start_new',topology=topology)
    source=Path(source_setting)
    if not source.is_absolute():source=Path(config['data_root'])/source
    candidates=[source,source.with_name(source.name+'.prev')]
    candidates=[p for p in candidates if p.exists()]
    if not candidates:return dict(mode='start_new_no_previous_checkpoint',topology=topology)
    errors=[];agent=PowderSACAgent(make_sac_config(config),'cpu')
    for p in candidates:
        try:agent.load(p,load_replay=True);source=p;break
        except Exception as exc:errors.append(f'{p}: {exc}')
    else:raise RuntimeError('Cannot inherit existing checkpoint: '+ '; '.join(errors))
    state=copy.deepcopy(agent.training_state)
    if not state:raise ValueError('Source has no curriculum state')
    origin={'checkpoint':str(source.resolve()),'environment_steps':agent.environment_steps,
            'gradient_steps':agent.gradient_steps,'previous_batch_index':state['curriculum_batch_index'],
            'previous_topology':state.get('sampler_topology'),
            'note':'Learner/replay/curriculum retained; sampling batch cursor restarted for new topology.'}
    state.update(curriculum_batch_index=0,sampler_topology=topology,continuation_origin=origin)
    payload=torch.load(source,map_location='cpu',weights_only=False)
    payload['training_state']=state
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp=destination.with_name(destination.name+'.bootstrap.tmp')
    torch.save(payload,temp);os.replace(temp,destination)
    destination.with_suffix('.bootstrap.json').write_text(json.dumps(origin,indent=2)+'\n')
    return dict(mode='inherited_checkpoint',checkpoint=str(destination),topology=topology,origin=origin)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--world-size',type=int,required=True)
    a=ap.parse_args();print(json.dumps(prepare(a.config,a.world_size)),flush=True)
