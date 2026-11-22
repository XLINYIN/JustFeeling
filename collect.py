"""Foreground multi-GPU shared queue, forward/reverse claiming and per-probe resume."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from protocol import ROOT, PROTOCOL, canonical, file_hash, fingerprint, load_manifest, make_contract, validate_chunk, write_json
from gpu_selection import discover_5090

STOP=threading.Event()
PRINT_LOCK=threading.Lock()
FATAL=re.compile(r'Patch buffer overflow|Contact buffer overflow|CUDA error|PhysX (?:ABORT )?error|\[Error\].*physx|Fatal Python error|Segmentation fault|terminate called|out of memory|^\s*Traceback \(most recent call last\):|\[crash\].*(?:A crash has occurred|Wrote dump file)',re.I)

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def emit(event,**kw):
    with PRINT_LOCK: print(canonical(dict(time=now(),event=event,**kw)),flush=True)

def lock(path,blocking=False):
    import fcntl
    path.parent.mkdir(parents=True,exist_ok=True)
    f=path.open('a+')
    try: fcntl.flock(f,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
    except BlockingIOError: f.close(); return None
    return f

def jobs_for(rows,n):
    return [(f'batch_{i//n:04d}',rows[i:i+n]) for i in range(0,len(rows),n)]

def read_chunks(job,rows,digest,steps):
    result={}
    for step in steps:
        p=job/'checkpoints'/(step['step_id']+'.json')
        if p.exists(): result[step['step_id']]=validate_chunk(json.loads(p.read_text()),rows,digest,step['step_id'])
    return result

def stop_child(child):
    try: os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError: pass
    try: child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try: os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        child.wait()

def execute(job,rows,contract,child_python,gpu,held_locks,step_limit=0):
    digest=fingerprint(contract); steps=contract['steps']
    previous=read_chunks(job,rows,digest,steps)
    remaining=[s for s in steps if s['step_id'] not in previous]
    if step_limit: remaining=remaining[:step_limit]
    if not remaining:
        if len(previous)==len(steps):
            write_json(job/'completion.json',dict(contract_sha256=digest,finished_at=now(),trials=len(rows)*len(steps)))
        return
    attempt=job/'attempts'/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True)
    request=dict(rows=rows,steps=remaining,contract_sha256=digest)
    write_json(attempt/'request.json',request)
    cmd=[child_python,'-u',str(ROOT/'worker.py'),'--request',str(attempt/'request.json'),'--headless','--device','cuda:0']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],OMNI_KIT_ACCEPT_EULA='YES',ACCEPT_EULA='Y',PYTHONUNBUFFERED='1')
    emit('batch_start',batch=job.name,gpu=gpu['index'],envs=len(rows),remaining_steps=len(remaining),log=str(attempt/'worker.log'))
    allowed={s['step_id'] for s in remaining}; received=set()
    with (attempt/'worker.log').open('w',encoding='utf-8') as out:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,
                               pass_fds=tuple(f.fileno() for f in held_locks))
        try:
            with (attempt/'worker.log').open(encoding='utf-8',errors='replace') as reader:
                pending=''
                while True:
                    pending+=reader.read(); lines=pending.split('\n'); pending=lines.pop()
                    rc=child.poll()
                    if rc is not None:
                        lines+=(pending+reader.read()).splitlines(); pending=''
                    for line in lines:
                        if '[previous crash]' not in line.lower() and FATAL.search(line):
                            raise RuntimeError('Physics/runtime error: '+line[:800])
                        if line.startswith('[CHECKPOINT] '):
                            msg=json.loads(line[len('[CHECKPOINT] '):]); sid=msg['step_id']
                            if sid not in allowed or sid in received: raise ValueError('unexpected/duplicate checkpoint marker')
                            src=attempt/(sid+'.json')
                            if file_hash(src)!=msg['sha256']: raise ValueError('checkpoint checksum mismatch')
                            chunk=validate_chunk(json.loads(src.read_text()),rows,digest,sid)
                            if chunk['audit_sha256']!=file_hash(attempt/'material_audits.json'): raise ValueError('material audit changed')
                            write_json(job/'checkpoints'/(sid+'.json'),chunk)
                            received.add(sid)
                            emit('probe_saved',batch=job.name,gpu=gpu['index'],step=sid,
                                 batch_completed_trials=(len(previous)+len(received))*len(rows),batch_total_trials=len(rows)*len(steps),
                                 invalid=sum(not r['valid'] for r in chunk['records']))
                    if rc is not None:
                        if rc!=0: raise RuntimeError(f'worker exit code {rc}; inspect {attempt}/worker.log')
                        break
                    if STOP.is_set(): raise InterruptedError('launcher interrupted; completed checkpoints kept')
                    time.sleep(.4)
            if received!=allowed: raise ValueError('worker exited without all requested checkpoints')
            write_json(attempt/'accepted.json',dict(time=now(),exit_code=rc,steps=sorted(received)))
            if len(previous)+len(received)==len(steps):
                write_json(job/'completion.json',dict(contract_sha256=digest,finished_at=now(),trials=len(rows)*len(steps)))
                emit('batch_complete',batch=job.name,trials=len(rows)*len(steps))
        except BaseException as e:
            stop_child(child)
            write_json(attempt/'scheduler_failure.json',dict(time=now(),error=str(e),saved_steps=sorted(received)))
            raise

def status(root,contract,rows):
    jobs=jobs_for(rows,contract['envs_per_gpu']); digest=fingerprint(contract)
    count=0; valid=0; complete=0
    for jid,part in jobs:
        chunks=read_chunks(root/'jobs'/jid,part,digest,contract['steps'])
        complete+=len(chunks)==len(contract['steps'])
        records=[r for c in chunks.values() for r in c['records']]
        count+=len(records); valid+=sum(r['valid'] for r in records)
    return dict(completed_trials=count,valid_trials=valid,flagged_trials=count-valid,
                expected_trials=len(rows)*len(contract['steps']),completed_batches=complete,total_batches=len(jobs))

def merge(root,contract,rows):
    guard=lock(root/'.merge.lock')
    if guard is None: return
    try:
        digest=fingerprint(contract); all_records={}; totals=status(root,contract,rows)
        if totals['completed_trials']!=totals['expected_trials']: raise ValueError('cannot merge incomplete collection')
        for jid,part in jobs_for(rows,contract['envs_per_gpu']):
            for chunk in read_chunks(root/'jobs'/jid,part,digest,contract['steps']).values():
                for r in chunk['records']:
                    key=(r['powder_id'],r['step_id'])
                    if key in all_records: raise ValueError('duplicate trial')
                    all_records[key]=r
        output=root/'endpoint_records.jsonl'; tmp=root/'endpoint_records.jsonl.tmp'
        with tmp.open('w',encoding='utf-8',newline='\n') as f:
            for row in rows:
                probes=[all_records[(row['powder_id'],s['step_id'])] for s in contract['steps']]
                r=dict(row,dataset_version=PROTOCOL['version'],protocol=PROTOCOL,
                       manifest_row_sha256=fingerprint(row),probes=probes,all_probes_valid=all(x['valid'] for x in probes))
                f.write(canonical(r)+'\n')
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,output)
        write_json(root/'completion.json',dict(status='complete' if not totals['flagged_trials'] else 'complete_with_flagged_trials',
                    finished_at=now(),contract_sha256=digest,output_sha256=file_hash(output),**totals))
        emit('collection_complete',output=str(output),**totals)
    finally: guard.close()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--direction',choices=['forward','reverse'],default='forward')
    ap.add_argument('--output',type=Path,default=ROOT/'runs/collection_v1')
    ap.add_argument('--envs-per-worker','--envs-per-gpu',dest='envs_per_gpu',type=int,default=12,
                    help='environments in each Isaac process; legacy --envs-per-gpu is an alias')
    ap.add_argument('--workers-per-gpu',type=int,default=8,help='independent Isaac processes per visible 5090')
    ap.add_argument('--python',default=sys.executable)
    ap.add_argument('--status',action='store_true'); ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--merge',action='store_true'); ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--max-batches',type=int,default=0,help='stop each worker slot after this many claimed batches; 0 means all')
    ap.add_argument('--step-limit',type=int,default=0,help='test checkpoint/resume; max new steps per claimed batch')
    a=ap.parse_args()
    if a.envs_per_gpu<1 or a.workers_per_gpu<1 or a.max_batches<0 or a.step_limit<0: ap.error('invalid count')
    if a.smoke and a.output==ROOT/'runs/collection_v1': a.output=ROOT/'runs/smoke_v1'
    rows=load_manifest()
    if a.smoke: rows=rows[:a.envs_per_gpu]
    contract=make_contract(rows,a.envs_per_gpu,a.smoke)
    if a.status:
        existing=json.loads((a.output/'contract.json').read_text())
        if existing['smoke']: rows=rows[:existing['envs_per_gpu']]
        print(canonical(status(a.output,existing,rows))); return
    if a.dry_run:
        print(canonical(dict(direction=a.direction,first_id=rows[0 if a.direction=='forward' else -1]['powder_id'],
            workers_per_gpu=a.workers_per_gpu,envs_per_worker=a.envs_per_gpu,
            envs_per_gpu=a.workers_per_gpu*a.envs_per_gpu,batches=len(jobs_for(rows,a.envs_per_gpu)),contract=contract,
            expected_trials=len(rows)*len(contract['steps'])))); return
    if os.name!='posix': raise SystemExit('Run collection on Linux with Isaac Lab.')
    a.output=a.output.resolve(); a.output.mkdir(parents=True,exist_ok=True)
    guard=lock(a.output/'.initialization.lock',blocking=True)
    try:
        path=a.output/'contract.json'
        if path.exists():
            if json.loads(path.read_text())!=contract: raise ValueError('Resume contract changed (code/inputs/environment count); restore original files or use a new output directory.')
        else:
            if (a.output/'jobs').exists(): raise ValueError('results without collection contract')
            write_json(path,contract)
    finally: guard.close()
    if a.merge: merge(a.output,contract,rows); return
    initial=status(a.output,contract,rows)
    if initial['completed_trials']==initial['expected_trials']:
        merge(a.output,contract,rows); return
    gpus=discover_5090()
    gpu_locks=[]
    try:
        for gpu in gpus:
            f=lock(a.output/'gpu_locks'/(gpu['uuid']+'.lock'))
            if f is None: raise RuntimeError(f'GPU {gpu["index"]} is already used by this collection. Specify disjoint GPU_IDS for simultaneous directions.')
            gpu_locks.append(f)
        def on_signal(signum,frame): STOP.set()
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,on_signal)
        jobs=jobs_for(rows,a.envs_per_gpu)
        if a.direction=='reverse': jobs.reverse()
        emit('start',direction=a.direction,gpus=gpus,workers_per_gpu=a.workers_per_gpu,
             envs_per_worker=a.envs_per_gpu,envs_per_gpu=a.workers_per_gpu*a.envs_per_gpu,
             total_workers=len(gpus)*a.workers_per_gpu,
             total_environments=len(gpus)*a.workers_per_gpu*a.envs_per_gpu,output=str(a.output),progress=initial)
        def on_gpu(gpu,gpu_lock,worker_slot):
            batches=0
            for jid,part in jobs:
                if STOP.is_set(): break
                job=a.output/'jobs'/jid
                claim=lock(job/'.claim.lock')
                if claim is None: continue
                try:
                    chunks=read_chunks(job,part,fingerprint(contract),contract['steps'])
                    if len(chunks)==len(contract['steps']): continue
                    write_json(job/'claim_info.json',dict(time=now(),host=socket.gethostname(),gpu=gpu,
                               worker_slot=worker_slot,direction=a.direction))
                    execute(job,part,contract,a.python,gpu,[claim,gpu_lock],a.step_limit)
                    batches+=1
                except BaseException:
                    STOP.set(); raise
                finally: claim.close()
                if a.max_batches and batches>=a.max_batches: break
        with ThreadPoolExecutor(max_workers=len(gpus)*a.workers_per_gpu) as pool:
            futures=[pool.submit(on_gpu,g,l,slot) for g,l in zip(gpus,gpu_locks)
                     for slot in range(a.workers_per_gpu)]
            errors=[]
            for future in futures:
                try: future.result()
                except BaseException as e: errors.append(str(e))
        final=status(a.output,contract,rows); emit('stopped',progress=final,errors=errors)
        if errors: raise SystemExit('\n'.join(errors))
        if final['completed_trials']==final['expected_trials']: merge(a.output,contract,rows)
        elif STOP.is_set(): raise SystemExit(130)
        else: emit('partial_or_other_launcher_active',message='Remaining jobs may be claimed by the opposite direction; rerun either entry to resume.')
    finally:
        for f in gpu_locks: f.close()

if __name__=='__main__': main()
