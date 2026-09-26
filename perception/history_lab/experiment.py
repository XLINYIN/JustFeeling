"""Reproducible single-GPU history experiments with powder-level splits.

Usage: python experiment.py --input data/endpoint_probes.jsonl --output results
The original 400 test powders are excluded from training and model selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn

try:
    from .models import ActionOnly, SetLatent, RidgeLatent, GroupedResidualSet
except ImportError:
    from models import ActionOnly, SetLatent, RidgeLatent, GroupedResidualSet


def stratified(rows, fraction, seed):
    # Match the original grouped split and ordering exactly.
    groups = {}
    for row in rows:
        groups.setdefault(str(row['powder_id']), []).append(row)
    buckets = [[] for _ in range(4)]
    for group in groups.values():
        angle = float(group[0]['aor_deg'])
        if not 15 <= angle <= 35:
            raise ValueError('AoR outside supported bins')
        buckets[min(int((angle - 15) // 5), 3)].append(group)
    rng = random.Random(seed)
    train, test = [], []
    for bucket in buckets:
        rng.shuffle(bucket)
        n = min(len(bucket) - 1, max(1, int(round(len(bucket) * fraction))))
        test.extend(row for group in bucket[:n] for row in group)
        train.extend(row for group in bucket[n:] for row in group)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def arrays(rows):
    data, before = [], []
    for row in rows:
        probes, masses = [], []
        if row.get('protocol_version') != 2:
            raise ValueError('Only protocol v2 accepted')
        for p in row['probes']:
            m0, m1 = p['mass_before_kg'], p['mass_after_kg']
            if not p['valid'] or m0 <= 0 or not 0 <= m1 / m0 <= 1.001:
                raise ValueError('Invalid endpoint in experiment input')
            a, speed = float(p['amplitude']), float(p['speed'])
            if not 0 <= a <= 1 or not 0 <= speed <= 1:
                raise ValueError('Action is not normalized')
            kind = p['kind']
            if kind not in ('incline', 'shake'):
                raise ValueError(kind)
            probes.append([float(kind == 'incline'), float(kind == 'shake'), a, speed, m1 / m0])
            masses.append(m0 * 1e6)
        if len(probes) != 10:
            raise ValueError('This experiment expects ten independent probes per powder')
        data.append(probes)
        before.append(masses)
    return np.asarray(data, np.float32), np.asarray(before, np.float32)


def evaluate_examples(data, before, k, seed=17, control='correct'):
    rng = np.random.default_rng(seed)
    n, p, _ = data.shape
    c = np.zeros((n*p, 9, 5), np.float32)
    mask = np.zeros((n*p, 9), bool)
    action, target, mass = [], [], []
    # A bijective derangement of complete powder histories. Each query stays
    # fixed; foreign history has the same size and valid action/outcome pairs.
    donors = np.roll(np.arange(n), max(1, n // 2))
    for i in range(n):
        for j in range(p):
            idx = rng.permutation([q for q in range(p) if q != j])[:k]
            donor = donors[i] if control == 'foreign' else i
            c[i*p+j, :k] = data[donor, idx]
            mask[i*p+j, :k] = True
            action.append(data[i,j,:4])
            target.append(data[i,j,4])
            mass.append(before[i,j])
    return c, mask, np.asarray(action), np.asarray(target), np.asarray(mass)


@torch.no_grad()
def predict(model, packed, device, control='correct'):
    c, mask, a, _, _ = packed
    pred = []
    for i in range(0, len(a), 512):
        tc = torch.tensor(c[i:i+512], device=device)
        tm = torch.tensor(mask[i:i+512], device=device)
        ta = torch.tensor(a[i:i+512], device=device)
        if control == 'mean_response':
            # Keep the same context actions but remove observed powder response.
            base = model.base if getattr(model, 'base', None) is not None else None
            if base is None:
                raise ValueError('mean_response control requires a base model')
            tc[..., 4] = base(None, None, tc[..., :4])
        pred.append(model(tc, tm, ta).cpu().numpy())
    return np.concatenate(pred)


def metrics(pred, packed):
    _, _, a, y, mass = packed
    result = {}
    for name, idx in [('all', np.ones(len(y), bool)), ('incline', a[:,0] > .5),
                      ('shake', a[:,1] > .5), ('incline_20_30deg', (a[:,0] > .5) & (a[:,2] >= 2/3))]:
        e = pred[idx] - y[idx]
        denom = np.sum((y[idx] - np.mean(y[idx]))**2)
        result[name] = dict(n=int(idx.sum()), mae=float(np.mean(abs(e))),
                            rmse=float(np.sqrt(np.mean(e**2))), bias=float(np.mean(e)),
                            mass_mae_mg=float(np.mean(abs(e)*mass[idx])),
                            r2=float(1 - np.sum(e**2)/denom))
    return result


def atomic_save(payload, path):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def factory(name, base):
    if name == 'action_only':
        return ActionOnly()
    if name == 'deterministic_set':
        return SetLatent()
    if name == 'residual_set':
        return SetLatent(copy.deepcopy(base))
    if name == 'ridge_latent':
        return RidgeLatent(copy.deepcopy(base))
    if name == 'grouped_residual_set':
        return GroupedResidualSet(copy.deepcopy(base))
    raise ValueError(name)


def train(name, base, train_data, val_packs, args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    run = args.output / f'{name}_seed{seed}'
    run.mkdir(parents=True, exist_ok=True)
    model = factory(name, base).to(args.device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-5)
    g = torch.Generator(device=args.device).manual_seed(seed+1)
    start, best = 0, float('inf')
    latest = run / 'latest.pt'
    signature = dict(data_sha256=args.data_sha256, model=name, seed=seed, batch=args.batch_size,
                     lr=args.lr, protocol='ratio_only_v1', split_seed=20260923, val_seed=20260925)
    if latest.exists():
        ck = torch.load(latest, map_location=args.device, weights_only=False)
        if ck['signature'] != signature:
            raise ValueError('Resume signature mismatch')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        g.set_state(ck['generator'].cpu())
        torch.set_rng_state(ck['torch_rng'].cpu())
        if args.device.startswith('cuda'):
            torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
        start, best = ck['step'], ck['best']
    n, p, _ = train_data.shape
    b = args.batch_size
    data = torch.tensor(train_data, device=args.device)
    arange = torch.arange(p, device=args.device)[None,:]
    batch_idx = torch.arange(b, device=args.device)
    tic = time.monotonic()
    for step in range(start+1, args.steps+1):
        model.train()
        rows = torch.randint(n, (b,), generator=g, device=args.device)
        target_idx = torch.randint(p, (b,), generator=g, device=args.device)
        selected = data[rows]
        score = torch.rand((b,p), generator=g, device=args.device)
        score[batch_idx, target_idx] = 2
        order = score.argsort(-1)[:,:9]
        context = selected.gather(1, order.unsqueeze(-1).expand(-1,-1,5))
        k = torch.randint(1,10,(b,1), generator=g, device=args.device)
        mask = arange[:,:9] < k
        target = selected[batch_idx,target_idx]
        out = model(context, mask, target[:,:4])
        loss = ((out-target[:,4])**2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            scores = [metrics(predict(model,v,args.device),v)['all']['mae'] for v in val_packs]
            score = float(np.mean(scores))
            record = dict(model=name, seed=seed, step=step, train_mse=float(loss.detach()),
                          val_mae=score, val_mae_k1_3_5_9=scores, elapsed_s=time.monotonic()-tic)
            print(json.dumps(record), flush=True)
            with (run/'training.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(record)+'\n')
            if score < best:
                best = score
                atomic_save(dict(model=model.state_dict(), step=step, signature=signature,
                                 val_mae=score), run/'best.pt')
            atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step,
                             best=best, signature=signature, generator=g.get_state(),
                             torch_rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state() if args.device.startswith('cuda') else None), latest)
    ck = torch.load(run/'best.pt', map_location=args.device, weights_only=False)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, dict(model=name, seed=seed, best_step=ck['step'], val_mae=ck['val_mae'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--eval-every',type=int,default=500)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--seeds',type=int,nargs='+',default=[41])
    p.add_argument('--models',nargs='+',default=['action_only','deterministic_set','residual_set','ridge_latent'])
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--final-test',action='store_true',help='Evaluate preselected runs on held-out test powders')
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.device.startswith('cuda'):
        torch.cuda.set_device(args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    args.data_sha256 = hashlib.sha256(args.input.read_bytes()).hexdigest()
    rows = [json.loads(x) for x in args.input.read_text(encoding='utf-8').splitlines() if x.strip()]
    original_train, test_rows = stratified(rows,.2,20260923)
    train_rows, val_rows = stratified(original_train,.2,20260925)
    idsets = [set(str(r['powder_id']) for r in split) for split in (train_rows,val_rows,test_rows)]
    assert all(not idsets[i] & idsets[j] for i in range(3) for j in range(i))
    assert sum(map(len,idsets)) == len(rows), 'Repeated powder records require a revised sampler'
    split = dict(data_sha256=args.data_sha256, train=sorted(idsets[0]),validation=sorted(idsets[1]),test=sorted(idsets[2]))
    (args.output/'split.json').write_text(json.dumps(split,indent=2),encoding='utf-8')
    (args.output/'config.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2),encoding='utf-8')
    train_data, _ = arrays(train_rows)
    val_data, val_mass = arrays(val_rows)
    val_packs = [evaluate_examples(val_data,val_mass,k) for k in (1,3,5,9)]
    results, trained = [], []
    for seed in args.seeds:
        base = None
        for name in args.models:
            if name != 'action_only' and base is None:
                base = ActionOnly().to(args.device)
                ck = torch.load(args.output/f'action_only_seed{seed}'/'best.pt',map_location=args.device,weights_only=False)
                base.load_state_dict(ck['model'])
            model, info = train(name,base,train_data,val_packs,args,seed)
            if name == 'action_only':
                base = copy.deepcopy(model)
            trained.append((model,info))
            results.append(info)
            (args.output/'validation_summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    if args.final_test:
        test_data,test_mass = arrays(test_rows)
        final = []
        for model,info in trained:
            report = dict(info)
            for k in (0,1,3,5,9):
                packed = evaluate_examples(test_data,test_mass,k)
                pred = predict(model,packed,args.device)
                report[f'k{k}'] = metrics(pred,packed)
                if k == 9:
                    np.savez_compressed(args.output/f"{info['model']}_seed{info['seed']}_test_predictions.npz",
                                        prediction=pred,target=packed[3],before_mg=packed[4],actions=packed[2],
                                        powder_ids=np.repeat([r['powder_id'] for r in test_rows],10))
            foreign = evaluate_examples(test_data,test_mass,9,control='foreign')
            report['foreign_k9'] = metrics(predict(model,foreign,args.device),foreign)
            if getattr(model,'base',None) is not None:
                pack = evaluate_examples(test_data,test_mass,9)
                report['mean_response_k9'] = metrics(predict(model,pack,args.device,'mean_response'),pack)
            pack = evaluate_examples(test_data,test_mass,9)
            rev = (pack[0][:,::-1].copy(),pack[1][:,::-1].copy(),*pack[2:])
            report['permutation_max_abs_error'] = float(np.max(abs(predict(model,pack,args.device)-predict(model,rev,args.device))))
            final.append(report)
        (args.output/'test_results.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    print(json.dumps({'event':'complete','runs':results}),flush=True)


if __name__ == '__main__':
    main()
