"""CPU collectives allow multiple Isaac/CUDA samplers on the same GPU.

No CUDA tensor is handed to Gloo, and no duplicate-device NCCL group is
created. CUDA is used for simulation, inference and the single rank0 learner.
"""
import hashlib
import torch
import torch.distributed as _dist

ReduceOp = _dist.ReduceOp

def init_process_group(**kwargs):
    kwargs['backend']='gloo'
    return _dist.init_process_group(**kwargs)

@torch.no_grad()
def broadcast(tensor, src=0):
    host=tensor.detach().to('cpu').contiguous()
    _dist.broadcast(host,src=src)
    tensor.copy_(host.to(tensor.device))

@torch.no_grad()
def all_reduce(tensor,op=ReduceOp.SUM):
    host=tensor.detach().to('cpu').contiguous()
    _dist.all_reduce(host,op=op)
    tensor.copy_(host.to(tensor.device))

def _cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:_cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [_cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu(v) for v in value)
    return value

def broadcast_object_list(items,src=0):
    if _dist.get_rank()==src:
        items[:]=[_cpu(v) for v in items]
    _dist.broadcast_object_list(items,src=src,device=torch.device('cpu'))

def gather_object(value,output,dst=0):
    _dist.gather_object(_cpu(value),output,dst=dst)

def barrier():_dist.barrier()
def destroy_process_group():_dist.destroy_process_group()

@torch.no_grad()
def broadcast_module(module,src=0):
    # One message per model, rather than one message per parameter tensor.
    state=list(module.state_dict().values())
    if not state:return
    if any(x.dtype!=torch.float32 for x in state):raise ValueError('Expected FP32 policy state')
    packed=torch.cat([x.detach().reshape(-1).cpu() for x in state])
    _dist.broadcast(packed,src=src)
    start=0
    for x in state:
        x.copy_(packed[start:start+x.numel()].view_as(x).to(x.device));start+=x.numel()

def module_hash(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
