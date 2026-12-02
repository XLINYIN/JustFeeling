"""GPU-aware launcher with frozen inputs, validated resume and owned-process cleanup."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from prepare_search import ROOT, POWDER_NAMES, atomic_write, canonical, output_path, prepare, read


def visible_gpus():
    explicit = os.environ.get('GPU_LIST')
    inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
    mask = explicit if explicit is not None else inherited
    if mask is not None:
        selectors = [x.strip() for x in mask.split(',')]
        if not selectors or any(x in ('', '-1', 'NoDevFiles', 'none', 'void') for x in selectors):
            raise RuntimeError('GPU visibility mask disables CUDA; no fallback to other GPUs.')
        if len(selectors) != len(set(selectors)):
            raise RuntimeError('Duplicate GPU identifiers in visibility mask.')
    else:
        selectors = None
    env = os.environ.copy()
    if explicit is not None:
        env['CUDA_VISIBLE_DEVICES'] = explicit
    probe = subprocess.run([sys.executable, '-c',
        'import torch,json; print(json.dumps({"count":torch.cuda.device_count()}))'],
        env=env, check=True, capture_output=True, text=True)
    count = json.loads(probe.stdout.strip().splitlines()[-1])['count']
    if count < 1:
        raise RuntimeError('No CUDA GPU is visible in the activated environment.')
    if selectors is None:
        selectors = [str(i) for i in range(count)]
    if len(selectors) != count:
        raise RuntimeError(f'GPU mask has {len(selectors)} entries, but CUDA sees {count}; specify a valid GPU_LIST.')
    return selectors


def validate_result(record, row):
    if record.get('status') != 'ok' or record.get('candidate_key') != row['candidate_key']:
        raise RuntimeError('Invalid completed candidate identity/status')
    if record.get('search_plan_row') != row:
        raise RuntimeError('Completed candidate uses a different plan row')
    p = record['parameters']
    for name, value in row['parameters'].items():
        if not math.isclose(p[name], value, rel_tol=1e-9, abs_tol=1e-12):
            raise RuntimeError('Completed candidate parameter differs: '+name)
    assert p['particle_count']==row['particle_count']==2000 and p['size_preset']=='d0p6mm'
    expected=row['expected_shape_counts']
    assert record['shape_counts']['sphere']==expected['sphere']
    assert record['shape_counts']['triangle_trimer']==expected['triangle_trimer']
    assert p['trimer_fraction']==row['trimer_fraction'] and record['seed']==row['seed']
    assert record['numerical_particle_mass_scale']==5
    assert math.isclose(p['nominal_radius_m'], .0003)
    assert record['inertia_audit_protocol']=='legacy-nominal-sphere'
    ratio=p['dynamic_static_ratio']
    cf=record['contact_friction']
    for key, target in [('particle_apparatus',.1),('particle_measurement_plate',4.),('particle_particle',p['static_friction'])]:
        assert cf[key]==dict(static_friction=target,dynamic_friction=target*ratio)
    assert cf['measurement_plate_override_collider_paths']==['/World/AoR/MeasurementPlate']
    assert record['angle_of_repose']['minimum_released_fraction']==.75
    a=record['apparatus']
    assert math.isclose(a['plate_diameter_m'],.015)
    assert math.isclose(a['funnel_bottom_z_m']-a['plate_top_z_m'],.021)
    assert math.isclose(a['funnel_height_m'], .024)
    assert math.isclose(a['funnel_outlet_diameter_m'], .0048)


def completed_results(output, rows, shards):
    by_key={r['candidate_key']:(i,r) for i,r in enumerate(rows)}
    completed=set()
    for path in (output/'results').glob('shard_*/candidates/*.json'):
        if path.name.endswith('.error.json'):
            continue
        key=path.stem
        if key not in by_key or key in completed:
            raise RuntimeError('Foreign/duplicate result: '+str(path))
        index,row=by_key[key]
        if path.parent.parent.name != f'shard_{index%shards}':
            raise RuntimeError('Result belongs to a different shard topology: '+str(path))
        validate_result(read(path),row)
        completed.add(key)
    return completed


def command_for(output, shard, shards, max_hours=None):
    command=[sys.executable,str(ROOT/'engine/run_rigid_aor.py'),'--headless','--livestream','0',
        '--device','cuda:0','--config',str(output/'effective_config.json'),
        '--batch-plan',str(output/'plan.jsonl'),'--batch-output-dir',str(output/'results'/f'shard_{shard}'),
        '--batch-shard-count',str(shards),'--batch-shard-index',str(shard),
        '--measurement-plate-static-friction','4','--apparatus-static-friction','.1',
        '--rolling-inertia-mode','legacy_sphere','--minimum-released-fraction','.75','--render-every','100']
    if max_hours is not None:
        command+=['--max-hours',str(max_hours)]
    return command


def run(args, config, rows, output):
    selectors=visible_gpus()
    if os.environ.get("PLATE4_REQUIRE_GPUS") and len(selectors)!=int(os.environ["PLATE4_REQUIRE_GPUS"]):
        raise RuntimeError(f"Four-card launch requires four visible GPUs; found {selectors}")
    per_gpu=int(os.environ.get('PROCESSES_PER_GPU',config['paired_search']['processes_per_gpu']))
    if per_gpu<1:
        raise ValueError('PROCESSES_PER_GPU must be positive')
    shards=len(selectors)*per_gpu
    if shards>len(rows):
        raise ValueError('More workers than candidates')
    topology=output/'topology.json'
    if topology.exists() and read(topology)['shard_count']!=shards:
        raise RuntimeError(f"Resume needs {read(topology)['shard_count']} shards, current topology gives {shards}.")
    completed=completed_results(output,rows,shards)
    print(f'[CHECK] Python={sys.executable}',flush=True)
    print(f'[CHECK] GPUs={selectors} per_gpu={per_gpu} shards={shards} candidates={len(rows)} completed={len(completed)}',flush=True)
    if args.check:
        print('[CHECK] No Isaac simulation launched.',flush=True)
        print('[COMMAND] '+json.dumps(command_for(output,0,shards,args.max_hours)),flush=True)
        return
    if (output/'STOP_REQUESTED').exists():
        raise RuntimeError('STOP_REQUESTED exists. Remove it explicitly before resuming.')
    if len(completed)==len(rows):
        print('[FINISHED] All candidates already complete; no workers launched.',flush=True)
        return
    if not topology.exists():
        atomic_write(topology,json.dumps(dict(shard_count=shards,initial_gpu_selectors=selectors,processes_per_gpu=per_gpu),indent=2)+'\n')
    (output/'logs').mkdir(exist_ok=True)
    active={}; logs=[]; return_codes={}; stopping=False; failed=False
    def request_stop(signum,frame):
        nonlocal stopping
        stopping=True
    def terminate_owned():
        for process in active.values():
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
        deadline=time.monotonic()+15
        while time.monotonic()<deadline and any(p.poll() is None for p in active.values()):
            time.sleep(.2)
        for process in active.values():
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGKILL)
            process.wait()
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    atomic_write(output/'launcher_pid.json',json.dumps(dict(pid=os.getpid(),script=str(Path(__file__).resolve())))+'\n')
    try:
        for shard in range(shards):
            if stopping:
                break
            subset=rows[shard::shards]
            if all(r['candidate_key'] in completed for r in subset):
                continue
            gpu=selectors[shard//per_gpu]
            env=os.environ.copy()
            env['CUDA_VISIBLE_DEVICES']=gpu
            env['PYTHONUNBUFFERED']='1'
            env['OMNI_KIT_ACCEPT_EULA']='YES'
            env.pop('LIVESTREAM',None)
            command=command_for(output,shard,shards,args.max_hours)
            if args.max_candidates_per_worker is not None:
                command+=['--max-candidates',str(args.max_candidates_per_worker)]
            log=(output/'logs'/f'shard_{shard}.log').open('a',encoding='utf-8')
            logs.append(log)
            log.write('\n[LAUNCH] '+json.dumps(dict(gpu=gpu,command=command))+'\n');log.flush()
            active[shard]=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            print(f'[START] shard={shard} gpu={gpu} pid={active[shard].pid}',flush=True)
        while active and not stopping:
            if (output/'STOP_REQUESTED').exists():
                stopping=True
                break
            for shard,process in list(active.items()):
                code=process.poll()
                if code is None:
                    continue
                return_codes[shard]=code
                active.pop(shard)
                print(f'[EXIT] shard={shard} code={code}',flush=True)
                if code:
                    failed=True;stopping=True
                    break
            if active and not stopping:
                time.sleep(2)
    finally:
        terminate_owned()
        for log in logs:
            log.close()
    done=completed_results(output,rows,shards)
    error_files=list((output/'results').glob('shard_*/candidates/*.error.json'))
    state='complete' if len(done)==len(rows) else ('failed' if failed or error_files else ('stopped' if stopping else ('paused' if args.max_candidates_per_worker is not None else 'incomplete')))
    atomic_write(output/'run_status.json',json.dumps(dict(status=state,completed=len(done),planned=len(rows),
        error_records=len(error_files),worker_exit_codes=return_codes),indent=2)+'\n')
    print(f'[FINISHED] status={state} completed={len(done)}/{len(rows)} errors={len(error_files)}',flush=True)
    if state=='failed' or (state=='incomplete' and args.max_hours is None):
        raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--side',choices=('forward','reverse'),default='forward',help='each direction runs all 20000 candidates in its own output directory')
    parser.add_argument('--prepare-only',action='store_true',help='freeze paired inputs without querying CUDA')
    parser.add_argument('--check',action='store_true',help='validate inputs, resume state and GPU visibility; do not run Isaac')
    parser.add_argument('--output-root',type=Path,default=None)
    parser.add_argument('--max-hours',type=float,default=None,help='optional per-worker runtime limit')
    parser.add_argument('--smoke',action='store_true',help='four fixed reference candidates in a separate directory')
    parser.add_argument('--max-candidates-per-worker',type=int,default=None)
    args=parser.parse_args()
    if args.max_candidates_per_worker is not None and args.max_candidates_per_worker<1:
        parser.error('candidate limit must be positive')
    if args.smoke:
        args.output_root=(args.output_root or ROOT/'verification')/'smoke'
    if args.max_hours is not None and args.max_hours<=0:
        parser.error('--max-hours must be positive')
    if args.prepare_only:
        _,rows,output=prepare(args.output_root,args.side,args.smoke)
        print(f'[PREPARED] {len(rows)} paired candidates: {output}')
        return
    # Lock before preparing any resumable files or querying GPUs.
    import fcntl
    settings=read(ROOT/'search_config.json')['paired_search']
    output=output_path(settings,args.side,args.output_root)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'launcher.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another launcher owns this output directory.')
        config,rows,output=prepare(args.output_root,args.side,args.smoke)
        run(args,config,rows,output)


if __name__=='__main__':
    main()
