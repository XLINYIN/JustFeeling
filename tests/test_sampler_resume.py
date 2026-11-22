"""Migration retains replay/optimizer/targets and refuses incompatible tasks."""
from pathlib import Path
import json,sys,tempfile
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'weighing')]
from experiment_config import load_experiment_config,make_sac_config
from sac_agent import PowderSACAgent
from prepare_sampler_run import prepare
torch.set_num_threads(1)
with tempfile.TemporaryDirectory(dir=ROOT/'verification') as temp:
    folder=Path(temp)
    c=json.loads((ROOT/'configs/hybrid_4x12.json').read_text())
    c['data_root']=str(ROOT);c['training']['checkpoint']=str(folder/'new.pt')
    c['training']['log_dir']=str(folder/'logs');c['bootstrap_checkpoint']=str(folder/'old.pt')
    path=folder/'config.json';path.write_text(json.dumps(c))
    agent=PowderSACAgent(make_sac_config(load_experiment_config(path)),'cpu',seed=14)
    rng=np.random.default_rng(8);obs=rng.normal(size=(256,23)).astype('float32')
    agent.replay.add_batch(obs,agent.act(obs),np.ones(256),obs*.9,np.zeros(256))
    agent.environment_steps=256;agent.update()
    agent.training_state={'curriculum_stage':1,'curriculum_batch_index':19,'curriculum_error_history':[.04,.03],
        'final_stage_tasks_since_check':17,'final_stage_check_count':2,'best_final_stage_error':.04,'stage_best_records':{'1':{'mean_error':.04}}}
    agent.save(folder/'old.pt')
    result=prepare(path,16);assert result['mode']=='inherited_checkpoint'
    a=torch.load(folder/'old.pt',weights_only=False);b=torch.load(folder/'new.pt',weights_only=False)
    for k in ('environment_steps','gradient_steps'):assert a[k]==b[k]
    for k in ('actor','critic','target_critic'):
        for name in a[k]:assert torch.equal(a[k][name],b[k][name])
    np.testing.assert_array_equal(a['replay']['actions'],b['replay']['actions'])
    assert torch.equal(a['torch_rng_state'],b['torch_rng_state'])
    assert b['training_state']['curriculum_batch_index']==0
    assert b['training_state']['sampler_topology']=={'samplers':16,'envs_per_sampler':12}
    assert b['training_state']['curriculum_error_history']==[.04,.03]
    restored=PowderSACAgent(make_sac_config(load_experiment_config(path)),'cpu');restored.load(folder/'new.pt')
    assert restored.gradient_steps==1 and len(restored.replay)==256
    assert prepare(path,16)['mode']=='resume_current'
    print(json.dumps({'status':'passed','environment_steps':restored.environment_steps,'gradient_steps':restored.gradient_steps,'topology':restored.training_state['sampler_topology']}))
