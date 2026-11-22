"""Four same-device samplers, one learner, CPU/GPU communication verification."""
import argparse,datetime,json,socket,sys,tempfile
from pathlib import Path
import numpy as np
import torch
import torch.multiprocessing as mp
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'weighing')]
import sampler_distributed as dist
from sac_agent import SACConfig,PowderSACAgent

def worker(rank,port,device,folder):
    torch.set_num_threads(1)
    store=torch.distributed.TCPStore('127.0.0.1',port,4,rank==0,timeout=datetime.timedelta(seconds=90),use_libuv=False)
    dist.init_process_group(store=store,rank=rank,world_size=4,timeout=datetime.timedelta(seconds=90))
    agent=PowderSACAgent(SACConfig(observation_dim=23,actor_hidden_dims=(32,32),critic_hidden_dims=(32,32),batch_size=16,replay_capacity=100),'cpu' if device=='cpu' else 'cuda:0',seed=31+rank)
    dist.broadcast_module(agent.actor)
    tensor=torch.tensor([rank+1.],device=agent.device);dist.all_reduce(tensor);assert tensor.item()==10
    rng=np.random.default_rng(90+rank);obs=rng.normal(size=(12,23)).astype('float32')
    action=agent.act(obs);payload=(rank,obs,action)
    gathered=[None]*4 if rank==0 else None;dist.gather_object(payload,gathered)
    if rank==0:
        assert [v[0] for v in gathered]==[0,1,2,3]
        for _,o,a in gathered:agent.replay.add_batch(o,a,np.ones(12),o*.9,np.zeros(12))
        for _ in range(4):agent.update()
    dist.broadcast_module(agent.actor)
    count=torch.tensor([agent.gradient_steps],device=agent.device);dist.broadcast(count);assert count.item()==4
    hashes=[None]*4 if rank==0 else None
    dist.gather_object(dist.module_hash(agent.actor),hashes)
    if rank==0:assert len(set(hashes))==1 and len(agent.replay)==48
    else:assert len(agent.replay)==0
    (Path(folder)/f'rank{rank}.json').write_text(json.dumps({'rank':rank,'policy_sha256':dist.module_hash(agent.actor),'replay':len(agent.replay),'updates':count.item()}))
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');a=ap.parse_args()
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    with tempfile.TemporaryDirectory(dir=ROOT/'verification') as tmp:
        mp.spawn(worker,args=(port,a.device,tmp),nprocs=4,join=True)
        result=[json.loads(p.read_text()) for p in sorted(Path(tmp).glob('*.json'))]
        print(json.dumps({'status':'passed','device':a.device,'workers':result}))
