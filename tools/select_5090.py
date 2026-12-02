"""Select all visible RTX5090 devices, respecting an explicit scheduler mask."""
import os,subprocess,sys

def select(text,mask=None):
    rows=[tuple(x.strip() for x in line.split(',')) for line in text.splitlines() if line.strip()]
    devices={key:(index,name) for index,uuid,name in rows for key in (index,uuid)}
    if mask is not None:
        requested=[s.strip() for s in mask.split(',') if s.strip()]
        if not requested:raise ValueError('Empty GPU mask')
        picked=[];seen=set()
        for token in requested:
            if token not in devices:raise ValueError('Unknown GPU identifier: '+token)
            index,name=devices[token]
            if '5090' not in name:raise ValueError('Requested GPU is not a5090: '+name)
            if index in seen:raise ValueError('Duplicate GPU identifier: '+token)
            seen.add(index);picked.append(token)
    else:picked=[index for index,uuid,name in rows if '5090' in name]
    if not picked:raise ValueError('No visible RTX5090; refusing to substitute another GPU model')
    return picked

if __name__=='__main__':
    result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader'],capture_output=True,text=True,check=True)
    mask=os.environ.get('GPU_IDS') or os.environ.get('CUDA_VISIBLE_DEVICES')
    try:print(','.join(select(result.stdout,mask)))
    except ValueError as exc:print(str(exc),file=sys.stderr);raise SystemExit(2)
