"""Immutable, simulator-independent collection contract and validation."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = 'plate4_d0p6_large_spoon_shake8_six_nohold_v1'
SEED = 20261116
PARAM_RANGES = {
    'static_friction': (.3, 2.2), 'dynamic_static_ratio': (.55, .95),
    'cohesion_bond_number': (0., 2.2), 'rolling_resistance_coefficient': (0., .35),
    'linear_damping': (0., .24), 'angular_damping': (0., 12.),
    'trimer_fraction': (.027, .33),
}
ACTIONS = [dict(action_id=f'v{int(v*100):02d}_i{a:02d}', incline_deg=a,
                shake_mm=8, shake_speed_factor=v)
           for v in (.1, .15) for a in (5, 10, 15)]
STEPS = [dict(step_id=f'{a["action_id"]}_r{r}', repeat_index=r, **a)
         for a in ACTIONS for r in range(3)]
STEP_MAP = {s['step_id']: s for s in STEPS}
PROTOCOL = dict(version=VERSION, actions=ACTIONS, repeats=3, shake_direction='negative_x_round_trip',
                settle_time_s_by_stage={'incline': 0., 'shake': 0., 'restore': .5},
                incline_speed_factor=.15, restore_speed_factor=.15, restore_pitch_deg=-3.,
                independent_refill=True, terminal_roll=False, spoon_asset='assets/727demo.usd', particle_count=1300,
                particle_radius_m=.0003, density_kg_m3=2000., numerical_mass_scale=5.,
                initial_drop_settle_time_s=.5, initial_preparation_roll_degrees=15.,
                initial_preparation_roll_speed_factor=.25,
                seed=SEED, normalization=dict(order=['incline','shake','speed','retention'],
                    incline_deg=[0,30], shake_mm=[2,16], speed_factor=[.1,.25]))

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str,(SEED,)+parts)).encode()).digest()[:8], 'big') % (2**63-1)

def refill_seed(row, repeat):
    # Common random initial placement across actions AND surface-friction bands.
    return seed_for('refill', row['base_powder_id'], repeat)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        f.write(canonical(value)+'\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name == 'posix':
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)

def load_manifest(smoke=False):
    folder=ROOT/('inputs_smoke' if smoke else 'inputs')
    rows = [json.loads(line) for line in (folder/'combinations.jsonl').read_text(encoding='utf-8').splitlines()]
    summary = json.loads((folder/'selection_summary.json').read_text(encoding='utf-8'))
    if file_hash(folder/'combinations.jsonl') != summary['manifest_sha256']:
        raise ValueError('manifest checksum changed')
    expected=3 if smoke else 6000
    if len(rows) != expected or len({r['powder_id'] for r in rows}) != expected:
        raise ValueError(f'expected {expected} unique powder/friction combinations')
    for row in rows:
        p=row['parameter_overrides']
        if (p['particle_radius'],p['particle_count'],p['numerical_mass_scale']) != (.0003,1300,5.):
            raise ValueError('unexpected large-spoon particle preset')
    return rows

def make_contract(rows, envs, smoke=False):
    sources = [p for p in ROOT.glob('*.py') if not p.name.startswith('test_')]
    sources += [p for p in (ROOT/'environment').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    return dict(protocol=PROTOCOL, envs_per_gpu=envs, smoke=smoke,
                manifest_sha256=fingerprint(rows), combinations=len(rows),
                steps=STEPS,
                code_sha256={p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(sources)})

def validate_chunk(chunk, rows, contract_hash, expected_step=None):
    if chunk['contract_sha256'] != contract_hash:
        raise ValueError('checkpoint contract differs')
    sid = chunk['step_id']
    if sid not in STEP_MAP or (expected_step is not None and sid != expected_step):
        raise ValueError('unexpected action/repeat')
    step = STEP_MAP[sid]
    if len(chunk['records']) != len(rows):
        raise ValueError('checkpoint missing environments')
    lookup = {r['powder_id']: r for r in rows}
    if {r['powder_id'] for r in chunk['records']} != set(lookup):
        raise ValueError('checkpoint combination mismatch')
    for r in chunk['records']:
        source = lookup[r['powder_id']]
        if r['manifest_row_sha256'] != fingerprint(source):
            raise ValueError('powder parameters changed')
        for key in ('step_id','repeat_index','action_id','incline_deg','shake_mm','shake_speed_factor'):
            if r[key] != step[key]: raise ValueError(f'action mismatch: {key}')
        if r['refill_seed'] != refill_seed(source, step['repeat_index']):
            raise ValueError('refill seed differs')
        m0, m1 = r['mass_before_kg'], r['mass_after_kg']
        if not (math.isfinite(m0) and m0 > 0 and math.isfinite(m1) and m1 >= 0):
            raise ValueError('invalid mass')
        if not math.isclose(r['retention_ratio_raw'], m1/m0, abs_tol=1e-10):
            raise ValueError('mass/retention inconsistent')
        good = m1 <= m0 + 1e-9
        if r['valid'] != good or r['mass_increase_anomaly'] == good:
            raise ValueError('incorrect anomaly flag')
        if not math.isclose(r['retention_ratio'], min(1.,m1/m0), abs_tol=1e-10):
            raise ValueError('clipped retention differs')
        if [s['stage'] for s in r['stages']] != ['incline','shake','restore']:
            raise ValueError('wrong stage order')
        for s in r['stages']:
            name=s['stage']
            amp={'incline':float(step['incline_deg']), 'shake':-.008, 'restore':-3.}[name]
            speed=step['shake_speed_factor'] if name=='shake' else .15
            if s['amplitude'] != amp or s['speed_factor'] != speed or s['settle_time_s'] != PROTOCOL['settle_time_s_by_stage'][name]:
                raise ValueError('stage protocol differs')
            if not s['completed'] or not math.isfinite(s['mass_kg']) or s['mass_kg'] < 0:
                raise ValueError('incomplete/invalid stage')
        if r['stages'][-1]['mass_kg'] != m1: raise ValueError('final mass differs')
        expected = [step['incline_deg']/30., (8.-2.)/14., (step['shake_speed_factor']-.1)/.15, r['retention_ratio']]
        if any(not math.isclose(a,b,abs_tol=1e-10) for a,b in zip(r['normalized_record'],expected)) or len(r['normalized_record']) != 4:
            raise ValueError('normalization mismatch')
    return chunk
