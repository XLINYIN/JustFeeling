"""Create an immutable paired plan from the original 20,000 candidates."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POWDER_NAMES = {'static_friction', 'dynamic_static_ratio', 'linear_damping',
                'angular_damping', 'cohesion_bond_number', 'rolling_resistance_coefficient'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(data, encoding='utf-8', newline='\n')
    temp.replace(path)


def immutable_write(path, data):
    if path.exists():
        if path.read_text(encoding='utf-8') != data:
            raise RuntimeError(f'Existing inputs differ: {path}. Use a NEW output directory.')
    else:
        atomic_write(path, data)


def transform(old, settings):
    assert old['size_preset'] == 'd0p3mm'
    assert set(old['parameters']) == POWDER_NAMES
    row = copy.deepcopy(old)
    row['reference_candidate_key'] = old['candidate_key']
    row['reference_protocol_version'] = old['protocol_version']
    row['protocol_version'] = settings['protocol']
    fixed = settings['fixed_contact_static_friction']
    row['parameters']['apparatus_static_friction'] = fixed['funnel_gate_catch']
    row['parameters']['measurement_plate_static_friction'] = fixed['measurement_plate']
    count = int(settings['particle_count'])
    row['particle_count'] = count
    trimer_count = int(round(count * row['trimer_fraction']))
    row['expected_shape_counts'] = dict(sphere=count-trimer_count, triangle_trimer=trimer_count,
                                       rigid_grains=count, collider_spheres=count+2*trimer_count)
    identity = {k: v for k, v in row.items() if k != 'candidate_key'}
    row['candidate_key'] = hashlib.sha256(canonical(identity).encode()).hexdigest()[:16]
    return row


def select_side(rows, side):
    """Each independent direction covers the full plan; cross-side duplicates are intentional."""
    if side == 'forward':
        return list(rows)
    if side == 'reverse':
        return list(reversed(rows))
    raise ValueError('side must be forward or reverse')


def output_path(settings, side, output_override=None):
    base = Path(output_override).expanduser().resolve() if output_override else ROOT/settings['output_directory']
    return base/side


def prepare(output_override=None, side='forward'):
    config = read(ROOT/'search_config.json')
    settings = config['paired_search']
    original = ROOT/settings['original_plan']
    with original.open(encoding='utf-8') as stream:
        old_rows = [json.loads(line) for line in stream if line.strip()]
    assert len(old_rows) == settings['expected_candidates'] == 20000
    assert settings['size_preset'] == 'd0p3mm'
    assert settings['particle_count'] == 2000
    assert settings['fixed_contact_static_friction'] == dict(measurement_plate=4.0, funnel_gate_catch=.1)
    assert settings['rolling_inertia_mode'] == 'legacy_sphere'
    assert settings['minimum_released_fraction'] == config['measurement']['minimum_released_fraction'] == .75
    # Keep the original protocol except the user-selected 2000 grains and original CLI release threshold.
    original_config = read(ROOT/'reference/original_config.json')
    expected_config = copy.deepcopy(original_config)
    expected_config['particle']['particle_count'] = settings['particle_count']
    expected_config['particle_size_presets']['d0p3mm']['particle_count'] = settings['particle_count']
    for section in ('particle', 'particle_size_presets', 'profiles', 'simulation', 'apparatus', 'visualization'):
        if config[section] != expected_config[section]:
            raise RuntimeError('Paired physical protocol changed: '+section)
    measurement = dict(original_config['measurement'], minimum_released_fraction=.75)
    assert config['measurement'] == measurement
    assert config['search'] == original_config['search']
    rows = [transform(r, settings) for r in old_rows]
    assert len({r['candidate_key'] for r in old_rows}) == len(old_rows)
    assert len({r['candidate_key'] for r in rows}) == len(rows)
    assert not ({r['candidate_key'] for r in old_rows} & {r['candidate_key'] for r in rows})
    full_count = len(rows)
    for i, row in enumerate(rows):
        row['original_plan_index'] = i
    rows = select_side(rows, side)
    sources = sorted((ROOT/'engine').glob('*.py')) + [ROOT/'prepare_search.py', ROOT/'launch_search.py',
              ROOT/'run_search.sh', ROOT/'run_search_reverse.sh', ROOT/'search_config.json', ROOT/'reference/original_config.json', original]
    plan_text = ''.join(canonical(r)+'\n' for r in rows)
    manifest = dict(protocol=settings['protocol'], candidate_count=len(rows),
        side=side, unique_candidate_count_across_sides=full_count,
        evaluations_if_both_sides_complete=2*full_count,
        cross_side_duplicates_allowed=True,
        original_index_first=rows[0]['original_plan_index'], original_index_last=rows[-1]['original_plan_index'],
        source_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        plan_sha256=hashlib.sha256(plan_text.encode()).hexdigest(),
        exact_original_powder_parameters_trimer_fractions_and_seeds=True,
        original_particle_count=4500, particle_count=settings['particle_count'],
        baseline_source='/data/260010243/Adaptive_Powder_AoR_8GPU_HighAoR/outputs/search_d0p3mm_auto_gpu_high_aor',
        fixed=settings['fixed_contact_static_friction'],
        note='Particle count and apparatus friction both change versus original. Fixed STATIC contact coefficients; dynamic values use each original shared ratio.')
    output = output_path(settings, side, output_override)
    output.mkdir(parents=True, exist_ok=True)
    immutable_write(output/'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    immutable_write(output/'plan.jsonl', plan_text)
    immutable_write(output/'effective_config.json', json.dumps(config, ensure_ascii=False, indent=2)+'\n')
    mapping = {r['candidate_key']: r['reference_candidate_key'] for r in rows}
    immutable_write(output/'old_new_key_mapping.json', json.dumps(mapping, indent=2)+'\n')
    return config, rows, output


if __name__ == '__main__':
    config, rows, output = prepare()
    print(f'Prepared {len(rows)} exact paired candidates in {output}')
