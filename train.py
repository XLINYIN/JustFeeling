"""Foreground supervised training with atomic epoch checkpoints and exact resume."""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from torch.nn import functional as F
from data import file_hash, fingerprint, load_data, grouped_split, make_views
from model import ACTIONS, FeelingTripleEncoder, MODEL_VERSION, FEATURE_NAMES, TARGET_NAMES

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'Powder_Probe_Plate4_0p6mm_LargeSpoon_6action'/'runs'/'collection_v1'


def now(): return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def atomic_checkpoint(path, value):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(value,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def metrics(truth,predictions):
    errors=predictions-truth[None]
    output={}
    for j,name in enumerate(TARGET_NAMES):
        e=errors[:,:,j]; variance=float(np.sum((truth[:,j]-truth[:,j].mean())**2))
        output[name]=dict(mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e**2))),
                          r2=1-float(np.mean(np.sum(e**2,axis=1)))/variance if variance>1e-12 else None,
                          mean_prediction_sd=float(predictions[:,:,j].std(axis=0).mean()))
    return output


@torch.no_grad()
def evaluate(model, rows, *, device, draws, seed, batch_size=512):
    model.eval(); rng=np.random.default_rng(seed); outputs=[]; losses=[]
    for _ in range(draws):
        c,y=make_views(rows,rng,views=1); preds=[]; total=0.
        for start in range(0,len(rows),batch_size):
            x=torch.from_numpy(c[start:start+batch_size,0]).to(device)
            truth=torch.from_numpy(y[start:start+batch_size]).to(device)
            result=model(x)
            total+=len(x)*float(F.smooth_l1_loss(result['normalized'],model.normalize_targets(truth)).cpu())
            preds.append(result['physical'].cpu().numpy())
        outputs.append(np.concatenate(preds)); losses.append(total/len(rows))
    predictions=np.stack(outputs); truth=np.stack([r.targets for r in rows])
    report=dict(combinations=len(rows),base_powders=len({r.base_powder_id for r in rows}),draws=draws,
                interpretation='Expected single-six-probe-view errors over fixed repeat draws; draws and friction variants are not independent base powders.',
                normalized_validation_loss=float(np.mean(losses)),metrics=metrics(truth,predictions))
    return report,predictions


def best_export(state):
    return dict(checkpoint_version='feeling_triple_inference_v1',model_version=MODEL_VERSION,
                model_state=state['best_model_state'],model_config=state['model_config'],
                feature_schema=list(FEATURE_NAMES),target_names=list(TARGET_NAMES),
                epoch=state['best_epoch'],validation=state['best_validation'],
                contract=state['contract'],split=state['split'])


def restore_history(out, state):
    """last.pt is the source of truth if interrupted between writes."""
    path=out/'history.jsonl'; rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try: r=json.loads(line)
            except json.JSONDecodeError: continue
            if r['epoch']<state['epoch']: rows.append(r)
    rows.append(state['last_event']); rows=sorted({r['epoch']:r for r in rows}.values(),key=lambda r:r['epoch'])
    if [r['epoch'] for r in rows] != list(range(1,state['epoch']+1)):
        raise ValueError('History does not cover the checkpoint epochs')
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf-8')
    os.replace(temp,path)
    atomic_checkpoint(out/'best.pt',best_export(state))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=DATA/'endpoint_records.jsonl')
    ap.add_argument('--metadata',type=Path,default=DATA/'completion.json')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'model')
    ap.add_argument('--epochs',type=int,default=150)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--hidden-dim',type=int,default=256)
    ap.add_argument('--lr',type=float,default=1e-3)
    ap.add_argument('--seed',type=int,default=20261116)
    ap.add_argument('--consistency-weight',type=float,default=.05)
    ap.add_argument('--eval-draws',type=int,default=16)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--stop-after-epoch',type=int,default=0,help='Checkpoint-boundary interruption for resume verification')
    args=ap.parse_args()
    if min(args.epochs,args.batch_size,args.eval_draws,args.threads)<1 or args.lr<=0 or args.consistency_weight<0:
        ap.error('Invalid training settings')
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.training.lock').open('a+')
    if os.name=='posix':
        import fcntl
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This output directory is already locked by a trainer')
    torch.set_num_threads(args.threads)
    random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    rng=np.random.default_rng(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    rows,metadata=load_data(args.input,args.metadata)
    sets,split=grouped_split(rows,args.seed)
    model=FeelingTripleEncoder(hidden_dim=args.hidden_dim).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    contract=dict(model_version=MODEL_VERSION,metadata=metadata,split_sha256=fingerprint(split),
                  source_sha256={name:file_hash(ROOT/name) for name in ('model.py','data.py','train.py')},
                  model_config=model.get_config(),epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,
                  seed=args.seed,consistency_weight=args.consistency_weight,eval_draws=args.eval_draws,
                  loss='Equal-weight SmoothL1 after fixed physical range normalization + two-view latent consistency',
                  selection='Lowest validation supervised loss; test used only after checkpoint selection')
    state=None
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        if state['contract']!=contract or state['split']!=split:
            raise ValueError('Resume contract mismatch; preserve this run and use a separate output directory')
        restore_history(out,state)
        if (out/'completion.json').exists():
            print(json.dumps(dict(event='already_complete',output=str(out),completion=json.loads((out/'completion.json').read_text()))),flush=True)
            return
        model.load_state_dict(state['model_state']);optimizer.load_state_dict(state['optimizer_state'])
        rng.bit_generator.state=state['numpy_rng_state'];random.setstate(state['python_rng_state'])
        torch.set_rng_state(state['torch_rng_state'])
        if args.device.startswith('cuda') and state['cuda_rng_state'] is not None:torch.cuda.set_rng_state(state['cuda_rng_state'],device=args.device)
        print(json.dumps(dict(event='resume',epoch=state['epoch'],best_epoch=state['best_epoch'],best_score=state['best_score'])),flush=True)
    elif any(p.name!='.training.lock' for p in out.iterdir()):
        # An interruption before the first checkpoint can restart only with the identical saved contract.
        cfg=out/'config.json'
        if not cfg.exists() or json.loads(cfg.read_text())['contract']!=contract or (out/'history.jsonl').exists():
            raise FileExistsError('Nonempty output without a recoverable checkpoint')
    atomic_json(out/'config.json',dict(contract=contract,device=args.device,torch_version=str(torch.__version__),
                counts={k:dict(combinations=len(v),base_powders=len({r.base_powder_id for r in v})) for k,v in sets.items()}))
    atomic_json(out/'split.json',split)
    print(json.dumps(dict(event='start',time=now(),device=args.device,counts={k:len(v) for k,v in sets.items()},
                          parameters=sum(p.numel() for p in model.parameters()),planned_epochs=args.epochs)),flush=True)
    start_epoch=state['epoch']+1 if state else 1
    best_score=state['best_score'] if state else float('inf')
    best_epoch=state['best_epoch'] if state else None
    best_model=state['best_model_state'] if state else None
    best_validation=state['best_validation'] if state else None
    train=sets['train']
    try:
        for epoch in range(start_epoch,args.epochs+1):
            started=time.monotonic();model.train();order=rng.permutation(len(train));sums=np.zeros(3);count=0
            for offset in range(0,len(order),args.batch_size):
                batch=[train[int(i)] for i in order[offset:offset+args.batch_size]];b=len(batch)
                c,y=make_views(batch,rng,views=2)
                x=torch.from_numpy(c.reshape(b*2,len(ACTIONS),4)).to(args.device)
                truth=torch.from_numpy(y).to(args.device)
                result=model(x)
                predictions=result['normalized'].reshape(b,2,3)
                target=model.normalize_targets(truth)[:,None,:].expand_as(predictions)
                supervised=F.smooth_l1_loss(predictions,target)
                latent=result['latent'].reshape(b,2,16)
                consistency=(latent[:,0]-latent[:,1]).square().mean()
                loss=supervised+args.consistency_weight*consistency
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.0,error_if_nonfinite=True);optimizer.step()
                sums+=b*np.array([loss.item(),supervised.item(),consistency.item()]);count+=b
            validation,_=evaluate(model,sets['validation'],device=args.device,draws=args.eval_draws,seed=args.seed+1001)
            score=validation['normalized_validation_loss']
            if score<best_score:
                best_score=score;best_epoch=epoch;best_validation=validation
                best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            event=dict(epoch=epoch,time=now(),epoch_wall_s=time.monotonic()-started,train_loss=float(sums[0]/count),
                       train_supervised_loss=float(sums[1]/count),train_consistency=float(sums[2]/count),
                       validation=validation,best_epoch=best_epoch,best_score=best_score)
            state=dict(checkpoint_version='feeling_triple_training_v1',epoch=epoch,model_state=model.state_dict(),
                       optimizer_state=optimizer.state_dict(),model_config=model.get_config(),best_model_state=best_model,
                       best_score=best_score,best_epoch=best_epoch,best_validation=best_validation,
                       numpy_rng_state=rng.bit_generator.state,python_rng_state=random.getstate(),
                       torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(args.device) if args.device.startswith('cuda') else None,
                       contract=contract,split=split,last_event=event)
            atomic_checkpoint(out/'last.pt',state)
            if best_epoch==epoch:atomic_checkpoint(out/'best.pt',best_export(state))
            with (out/'history.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(event,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
            print(json.dumps(event,allow_nan=False),flush=True)
            if args.stop_after_epoch and epoch>=args.stop_after_epoch and epoch<args.epochs:
                print(json.dumps(dict(event='checkpoint_stop',epoch=epoch)),flush=True);return
    except KeyboardInterrupt:
        print(json.dumps(dict(event='interrupted',resume_from_completed_epoch=state['epoch'] if state else 0)),flush=True)
        return
    model.load_state_dict(best_model)
    test,predictions=evaluate(model,sets['test'],device=args.device,draws=args.eval_draws,seed=args.seed+2001)
    truth=np.stack([r.targets for r in sets['test']]); train_mean=np.stack([r.targets for r in train]).mean(axis=0)
    baseline=np.broadcast_to(train_mean,(1,len(truth),3))
    bins={}
    for name in sorted({r.aor_bin for r in sets['test']}):
        indices=[i for i,r in enumerate(sets['test']) if r.aor_bin==name]
        bins[name]=dict(combinations=len(indices),base_powders=len({sets['test'][i].base_powder_id for i in indices}),
                        metrics=metrics(truth[indices],predictions[:,indices]))
    report=dict(best_epoch=best_epoch,last_epoch=state['epoch'],test=test,
                train_mean_baseline=dict(target_values=train_mean.tolist(),metrics=metrics(truth,baseline)),
                by_aor_bin=bins,test_prediction_summary=[dict(powder_id=r.powder_id,base_powder_id=r.base_powder_id,
                    true=r.targets.tolist(),mean=predictions[:,i].mean(axis=0).tolist(),sd=predictions[:,i].std(axis=0).tolist()) for i,r in enumerate(sets['test'])],
                notes=['Test base powders and source groups are disjoint from train and validation.',
                       'Input is six action descriptors plus retained mass ratios, with no labels/IDs/mass metadata.',
                       'Repeat draws estimate one-six-probe-view error; they do not increase independent powder count.',
                       'The new 16D latent is a new coordinate system and is not compatible with old weighing weights.'])
    atomic_json(out/'evaluation.json',report)
    atomic_json(out/'completion.json',dict(status='complete',time=now(),best_epoch=best_epoch,last_epoch=state['epoch'],
                                          best_sha256=file_hash(out/'best.pt'),evaluation_sha256=file_hash(out/'evaluation.json')))
    print(json.dumps(dict(event='finished',best_epoch=best_epoch,test=test,baseline=report['train_mean_baseline']),allow_nan=False),flush=True)


if __name__=='__main__':main()
