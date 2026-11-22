"""One Isaac application and one scene per claimed batch; checkpoint every probe."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import time
import traceback
from protocol import PROTOCOL, fingerprint, refill_seed, validate_chunk, write_json, file_hash

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    request=json.loads(args.request.read_text(encoding='utf-8'))
    rows=request['rows']; steps=request['steps']; n=len(rows)
    attempt=args.request.parent
    app=None; env=None
    try:
        app=AppLauncher(args).app
        import numpy as np
        import torch
        from environment.physics_env import ParallelPowderWeighingDirectEnv, PowderWeighingEnvCfg
        cfg=PowderWeighingEnvCfg()
        cfg.scene.num_envs=n; cfg.sim.device=args.device
        cfg.enable_ground_plane=False; cfg.auto_prepare_resets=False
        cfg.episode_length_s=120.; cfg.seed=PROTOCOL['seed']; cfg.target_seed=PROTOCOL['seed']
        cfg.macro_settle_time_s=.5
        cfg.powder_parameter_overrides_by_env=tuple(dict(r['parameter_overrides']) for r in rows)
        for k in ('initial_drop_settle_time_s','initial_preparation_roll_degrees','initial_preparation_roll_speed_factor'):
            if not np.isclose(getattr(cfg,k),PROTOCOL[k]): raise ValueError(f'reset protocol changed: {k}')
        if float(cfg.initial_spoon_rpy_degrees[1])!=-3.: raise ValueError('restore pitch changed')
        env=ParallelPowderWeighingDirectEnv(cfg)
        env.set_angle_of_repose_degrees([r['aor_deg'] for r in rows])
        audits=[]
        for i,r in enumerate(rows):
            audit=env.get_contact_friction_parameters(i)
            if not audit['particle_collider_binding_audit']['all_matched']:
                raise RuntimeError('particle collider material binding mismatch')
            for k in ('static_friction','dynamic_friction'):
                for pair,field in [('particle_particle',k),('particle_spoon','contact_surface_'+k)]:
                    if not np.isclose(audit['effective_from_authored_materials'][pair][k],r['parameter_overrides'][field],rtol=2e-6):
                        raise RuntimeError('effective friction differs from requested coefficient')
            audits.append(dict(powder_id=r['powder_id'],audit=audit))
        write_json(attempt/'material_audits.json',audits)
        print('[AUDIT_OK] '+json.dumps(dict(envs=n,audit_sha256=file_hash(attempt/'material_audits.json'))),flush=True)

        def masses():
            metrics=env.get_powder_metrics(force_refresh=True)
            if not all(bool(torch.isfinite(x).all()) for x in metrics.particle_positions_world):
                raise RuntimeError('nonfinite particle position')
            m=metrics.mass_on_spoon_kg.detach().cpu().numpy().copy()
            if not np.all(np.isfinite(m)&(m>=0)): raise RuntimeError('invalid measured mass')
            return m

        for step in steps:
            start=time.monotonic(); began=now()
            seeds=[refill_seed(r,step['repeat_index']) for r in rows]
            env.reset_independent_refill(seeds)
            if tuple(env.last_refill_seed_by_env)!=tuple(seeds): raise RuntimeError('refill seed not consumed')
            m0=masses()
            if not np.all(m0>0): raise RuntimeError('empty spoon after preparation')
            prepare_wall=time.monotonic()-start
            stages=[]
            for name,kind,amp,speed in [('incline','incline',float(step['incline_deg']),.15),
                                       ('shake','shake',-.008,step['shake_speed_factor']),
                                       ('restore','incline',-3.,.15)]:
                t=time.monotonic(); settle=PROTOCOL['settle_time_s_by_stage'][name]
                result=env.step_macro(kind,[amp]*n,speed_factor=[speed]*n,settle_time_s=settle,evaluate=False)
                macro=result[4]['macro_action']
                if bool(result[2].any()) or bool(result[3].any()) or not macro['completed']:
                    raise RuntimeError('unexpected truncation/reset or incomplete macro')
                mass=masses()
                stages.append(dict(stage=name,kind=kind,amplitude=amp,speed_factor=speed,settle_time_s=settle,
                    completed=True,mass_kg=mass.tolist(),simulated_time_s=macro['simulated_time_s'],wall_s=time.monotonic()-t))
            records=[]
            for i,r in enumerate(rows):
                before=float(m0[i]); after=stages[-1]['mass_kg'][i]; raw=after/before; ratio=min(1.,raw)
                records.append(dict(powder_id=r['powder_id'],base_powder_id=r['base_powder_id'],
                    manifest_row_sha256=fingerprint(r),**step,refill_seed=seeds[i],
                    mass_before_kg=before,mass_after_kg=after,retention_ratio_raw=raw,retention_ratio=ratio,
                    dropped_ratio_raw=1-raw,dropped_ratio=1-ratio,
                    valid=after<=before+1e-9,mass_increase_anomaly=after>before+1e-9,
                    normalized_record=[step['incline_deg']/30.,6./14.,(step['shake_speed_factor']-.1)/.15,ratio],
                    stages=[dict(s,mass_kg=s['mass_kg'][i]) for s in stages],
                    started_at=began,finished_at=now(),env_id=i,refill_prepare_wall_s=prepare_wall,
                    batch_wall_s=time.monotonic()-start))
            chunk=dict(contract_sha256=request['contract_sha256'],step_id=step['step_id'],records=records,
                       audit_sha256=file_hash(attempt/'material_audits.json'),worker_started_device=os.environ.get('CUDA_VISIBLE_DEVICES'))
            validate_chunk(chunk,rows,request['contract_sha256'],step['step_id'])
            path=attempt/(step['step_id']+'.json')
            write_json(path,chunk)
            print('[CHECKPOINT] '+json.dumps(dict(step_id=step['step_id'],sha256=file_hash(path))),flush=True)
    except BaseException:
        write_json(attempt/'failure.json',dict(time=now(),traceback=traceback.format_exc()))
        raise
    finally:
        if env is not None: env.close()
        if app is not None: app.close()

if __name__=='__main__': main()
