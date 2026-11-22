"""Select all permitted visible 5090 GPUs, using UUIDs to avoid CUDA reindexing."""
import csv
import os
import re
import subprocess

def select_5090(inventory, visible=None, requested=None):
    devices=[]
    for row in csv.reader(inventory.splitlines()):
        if row:
            if len(row)!=3:
                raise ValueError('Unexpected nvidia-smi inventory; expected index,name,uuid')
            index,name,uuid=(v.strip() for v in row)
            devices.append(dict(index=index,name=name,uuid=uuid))
    def resolve(raw):
        tokens=[s.strip() for s in raw.split(',')]
        if any(t in ('','-1') for t in tokens):
            raise ValueError('GPU visibility is empty or disabled')
        resolved=[]
        for t in tokens:
            matches=[d for d in devices if d['index']==t or (t.startswith('GPU-') and d['uuid'].startswith(t))]
            if len(matches)!=1:
                raise ValueError(f'GPU identifier is missing or ambiguous: {t}')
            if matches[0] in resolved:
                raise ValueError('Duplicate GPU identifier')
            resolved.append(matches[0])
        return resolved
    allowed=devices if visible is None else resolve(visible)
    if requested is not None:
        subset=resolve(requested)
        if any(d not in allowed for d in subset):
            raise ValueError('GPU_IDS requests a GPU hidden by CUDA_VISIBLE_DEVICES')
        allowed=subset
    result=[d for d in allowed if re.search(r'\b5090\b',d['name'])]
    if not result:
        raise RuntimeError('No visible NVIDIA 5090 GPUs. Refusing H100/other GPU fallback.')
    return result

def discover_5090():
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid',
                                       '--format=csv,noheader,nounits'],text=True)
    return select_5090(inventory,os.environ.get('CUDA_VISIBLE_DEVICES'),os.environ.get('GPU_IDS'))
