"""Foreground 4x12 simulation / learner / checkpoint integration check (Linux)."""
import json, os, subprocess, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
CONFIG=ROOT/'configs/verify_4x12_smoke.json'
RUN=ROOT/'runs/verify_4x12_smoke'
original=CONFIG.read_text()
env=dict(os.environ,CONFIG_PATH=str(CONFIG),VALIDATION_RUN='1',GPU_IDS='0',MASTER_PORT='29881')
records=[]
try:
    for phase,hours in [('initial',.045),('resume',.01)]:
        c=json.loads(original);c['training']['duration_hours']=hours
        CONFIG.write_text(json.dumps(c,indent=2)+'\n')
        start=time.monotonic()
        child=subprocess.Popen(['bash','train_4x12.sh'],env=env)
        RUN.mkdir(parents=True,exist_ok=True)
        with (RUN/f'gpu_{phase}.jsonl').open('a') as log:
            try:
                while child.poll() is None:
                    sample=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
                    log.write(json.dumps({'elapsed_s':time.monotonic()-start,'gpu':sample.stdout.strip()})+'\n');log.flush()
                    if time.monotonic()-start>1200:
                        child.terminate();raise TimeoutError('Integration run exceeded twenty minutes')
                    time.sleep(5)
                if child.returncode:raise RuntimeError(f'{phase}: launcher exited {child.returncode}')
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=650)
        finals=[];loads=[]
        for rank in range(4):
            text=(RUN/f'launcher_logs/worker_rank{rank}.log').read_text(errors='replace')
            rows=[]
            for line in text.splitlines():
                if line.startswith('{'):
                    try:rows.append(json.loads(line))
                    except json.JSONDecodeError:pass
            finals.append(next(r for r in reversed(rows) if r.get('event')=='sampler_final'))
            loads.append(next(r for r in rows if r.get('event')=='checkpoint_load_complete'))
            (RUN/f'{phase}_worker_rank{rank}.log').write_text(text)
            assert not any(s in text for s in ['worker_exception','worker_fatal_exception','CUDA out of memory','Patch buffer overflow'])
        assert len({r['actor_sha256'] for r in finals})==1
        assert len({r['gradient_steps'] for r in finals})==1 and finals[0]['gradient_steps']>0
        assert all(r['replay_size']==0 for r in finals[1:]) and finals[0]['replay_size']>0
        if records:
            assert loads[0]['gradient_steps']==records[-1]['finals'][0]['gradient_steps']
            assert finals[0]['gradient_steps']>loads[0]['gradient_steps']
            assert finals[0]['replay_size']>records[-1]['finals'][0]['replay_size']
        result={'phase':phase,'status':'passed','wall_seconds':time.monotonic()-start,'loads':loads,'finals':finals}
        records.append(result)
        (RUN/'verification.json').write_text(json.dumps(records,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    (RUN/'completion.json').write_text(json.dumps({'status':'passed','phases':2})+'\n')
except BaseException as exc:
    RUN.mkdir(parents=True,exist_ok=True)
    (RUN/'failure.json').write_text(json.dumps({'error':repr(exc)})+'\n')
    raise
finally:
    CONFIG.write_text(original)
