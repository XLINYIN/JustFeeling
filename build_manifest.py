"""Select from the frozen complete Plate4 forward snapshot; never resample on launch."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from protocol import ROOT, PARAM_RANGES, PROTOCOL, STEPS, SEED, canonical, file_hash, seed_for, write_json

def eligible(r):
    a=r.get('angle_of_repose', {})
    return (r.get('status')=='ok' and a.get('quality_ok') and r.get('settled')
            and a.get('released_fraction',0)>=.99 and r.get('stationary_fraction',0)>=.95
            and a.get('edge_azimuth_bins')==24 and a.get('edge_coverage_fraction',0)>=22/24 and a.get('fit_bin_count',0)>=4
            and a.get('r_squared',0)>=.95 and 20<=a.get('angle_deg',-1)<45)

def farthest_points(rows, n, rng):
    x=np.asarray([[(r['parameters'][k]-lo)/(hi-lo) for k,(lo,hi) in PARAM_RANGES.items()] for r in rows])
    selected=[]; d=np.full(len(rows), np.inf); index=rng.randrange(len(rows))
    for _ in range(n):
        selected.append(index)
        d=np.minimum(d,np.sum((x-x[index])**2,axis=1)); d[selected]=-1.
        index=int(np.argmax(d))
    return [rows[i] for i in selected]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args(); target=ROOT/('inputs_smoke' if a.smoke else 'inputs')
    if target.exists() and any(target.iterdir()):
        raise SystemExit('Inputs already frozen; refusing to replace or resample.')
    pool=[]; seen=set()
    files=sorted((a.source/'results').glob('shard_*/candidates/*.json'))
    if not files: raise SystemExit('Source must be a measured 0.6 mm Plate4 forward run directory.')
    digest=hashlib.sha256()
    for path in files:
        if path.name.endswith('.error.json'): continue
        raw=path.read_bytes()
        r=json.loads(raw)
        if r.get('status') != 'ok': continue
        if (path.stem != r['candidate_key'] or r['parameters']['size_preset'] != 'd0p6mm'
                or r['numerical_particle_mass_scale'] != 5 or not r['search_plan_row'].get('paired_0p3mm_key')):
            raise ValueError(f'Unexpected source identity or preset: {path}')
        digest.update(path.stem.encode()+hashlib.sha256(raw).digest())
        if not eligible(r): continue
        key=tuple(r['parameters'][k] for k in PARAM_RANGES)
        if key in seen: continue
        seen.add(key); pool.append(r)
    rng=random.Random(SEED); selected=[]; strata=[]
    if a.smoke:
        if not pool: raise ValueError('No eligible measured 0.6 mm powder for smoke test.')
        r=min(pool,key=lambda r:(abs(r['angle_of_repose']['angle_deg']-30.),r['candidate_key']))
        lo=int(r['angle_of_repose']['angle_deg']//5)*5
        r.update(selected_bin=f'{lo}-{lo+5}',selected_quartile=None)
        selected.append(r)
    for lo in (() if a.smoke else (20,25,30,35,40)):
        group=sorted([r for r in pool if lo<=r['angle_of_repose']['angle_deg']<lo+5],key=lambda r:(r['angle_of_repose']['angle_deg'],r['candidate_key']))
        for quartile, indices in enumerate(np.array_split(np.arange(len(group)),4)):
            band=[group[int(i)] for i in indices]
            if len(band)<100: raise ValueError(f'{lo}-{lo+5} degrees: {len(group)} eligible, need 400; wait for more AoR results')
            chosen=farthest_points(band,100,rng)
            for r in chosen: r['selected_bin']=f'{lo}-{lo+5}'; r['selected_quartile']=quartile
            selected.extend(chosen)
            strata.append(dict(aor_bin=f'{lo}-{lo+5}',quartile=quartile,eligible=len(band),selected=100,
                               eligible_aor_range=[band[0]['angle_of_repose']['angle_deg'],band[-1]['angle_of_repose']['angle_deg']]))
    selected.sort(key=lambda r:(r['angle_of_repose']['angle_deg'],r['candidate_key']))
    base=[]; combos=[]
    copy_keys=('shape','trimer_fraction','lobe_radius_scale','lobe_center_separation_scale','spacing_scale',
               'initial_jitter_radius_fraction','static_friction','dynamic_friction','linear_damping',
               'angular_damping','cohesion_bond_number','rolling_resistance_coefficient','restitution')
    for r in selected:
        p=r['parameters']; metric=r['angle_of_repose']; bid=r['candidate_key']
        if p['nominal_radius_m']!=.0003 or p['density_kg_m3']!=2000. or p['particle_count']!=2000:
            raise ValueError('unexpected source particle protocol')
        params={k:p[k] for k in copy_keys}
        params.update(particle_radius=.0003, density=2000., particle_count=1300,
                      numerical_mass_scale=5., shape_seed=seed_for('shape',bid))
        b=dict(base_powder_id=bid,aor_deg=metric['angle_deg'],aor_bin_deg=r['selected_bin'],
               aor_quartile=r['selected_quartile'],source_seed=r['seed'],paired_0p3mm_key=r['search_plan_row']['paired_0p3mm_key'],
               reference_candidate_key=r['search_plan_row']['reference_candidate_key'],
               split_group_id=r['search_plan_row']['reference_candidate_key'],
               source_aor_particle_count=2000,dynamic_static_ratio=p['dynamic_static_ratio'],
               aor_quality={k:metric[k] for k in ('quality_ok','r_squared','fit_bin_count','released_fraction','edge_coverage_fraction')},
               stationary_fraction=r['stationary_fraction'],parameter_overrides=params)
        base.append(b)
        low=.15; high=.30+.25*p['static_friction']; width=(high-low)/3.
        frng=random.Random(seed_for('friction',bid))
        for band in range(3):
            left=low+band*width; right=low+(band+1)*width
            mu=frng.uniform(left,right)
            combos.append(dict(b,powder_id=f'{bid}_f{band}',friction_band=band,
                friction_interval=[left,right],friction_conditional_range=[low,high],
                parameter_overrides=dict(params,contact_surface_static_friction=mu,
                    contact_surface_dynamic_friction=mu*p['dynamic_static_ratio'])))
    target.mkdir(parents=True,exist_ok=True)
    for name, rows in [('base_powders.jsonl',base),('combinations.jsonl',combos)]:
        (target/name).write_text(''.join(canonical(r)+'\n' for r in rows),encoding='utf-8',newline='\n')
    # Keep the original selected AoR measurements for reproducible provenance.
    with (target/'selected_aor_records.jsonl.gz').open('wb') as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as gz:
            gz.write(''.join(canonical(r)+'\n' for r in selected).encode())
    summary=dict(seed=SEED,source_snapshot=str(a.source),source_snapshot_digest=digest.hexdigest(),smoke=a.smoke,
        minimum_r_squared=.95, minimum_occupied_sectors=22, total_sectors=24,
        strict_eligible=len(pool),selected_base_powders=len(base),combinations=len(combos),
        total_trials=len(combos)*len(STEPS),strata=strata,
        selection='AoR count quartiles; 100 greedy farthest points per quartile in seven linearly normalized design parameters',
        parameter_normalization=PARAM_RANGES,friction_sampling='three equal-width bands in [0.15,0.30+0.25*particle_static_friction]; one uniform draw per band',
        friction_interpretation='sampling prior, not a calibrated physical law; dynamic/static ratio shared with powder',
        protocol=PROTOCOL, bins=dict(Counter(r['aor_bin_deg'] for r in base)),
        manifest_sha256=file_hash(target/'combinations.jsonl'),
        source_selected_sha256=file_hash(target/'selected_aor_records.jsonl.gz'))
    write_json(target/'selection_summary.json',summary)
    print(json.dumps({k:summary[k] for k in ('strict_eligible','selected_base_powders','combinations','total_trials','bins','manifest_sha256')},indent=2))

if __name__=='__main__': main()
