"""Prepare the powder catalog and three six-probe views from the verified collection."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

from perception.inference import PerceptionAgent
from perception.model import ACTIONS


ROOT = Path(__file__).resolve().parent
COLLECTION = ROOT.parent / 'Powder_Probe_Plate4_0p6mm_LargeSpoon_6action/runs/collection_v1'


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def collect_views(row):
    values = [[None for _ in ACTIONS] for _ in range(3)]
    for p in row['probes']:
        repeat = p['repeat_index']
        action = ACTIONS.index((p['shake_speed_factor'], p['incline_deg']))
        m0, m1, retention = p['mass_before_kg'], p['mass_after_kg'], p['retention_ratio']
        if (p['valid'] is not True or repeat not in (0, 1, 2) or values[repeat][action] is not None or
                p['shake_mm'] != 8 or p['powder_id'] != row['powder_id'] or not m0 > 0 or
                not 0 <= m1 <= m0 + 1e-9 or not 0 <= retention <= 1 or
                not math.isclose(retention, min(1., m1/m0), abs_tol=1e-10)):
            raise ValueError(f"Invalid trial for {row['powder_id']}")
        values[repeat][action] = retention
    if any(None in v for v in values):
        raise ValueError(f"Incomplete six-action collection for {row['powder_id']}")
    return values


def prepare(collection, checkpoint, split, destination):
    agent = PerceptionAgent(checkpoint)
    selected = set(agent.split[split]['powder_ids'])
    selected_bases = set(agent.split[split]['base_powder_ids'])
    completed = json.loads((collection/'completion.json').read_bytes())
    archive = collection/'endpoint_records.jsonl'
    if (completed['output_sha256'] != agent.source_sha256 or completed['status'] != 'complete'
            or completed['valid_trials'] != 108_000):
        raise ValueError('Expected the completed original perception training collection')

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as staging:
        scratch = Path(staging)
        packed = {}
        digest = hashlib.sha256()
        with archive.open('rb') as f, (scratch/'catalog.jsonl').open('w', encoding='utf8', newline='\n') as catalog:
            for line in f:
                digest.update(line)
                row = json.loads(line)
                pid = row['powder_id']
                if pid not in selected:
                    continue
                if pid in packed or row['base_powder_id'] not in selected_bases:
                    raise ValueError(f'Duplicated or misassigned powder {pid}')
                packed[pid] = collect_views(row)
                fields = ('powder_id', 'base_powder_id', 'aor_bin_deg', 'aor_deg', 'friction_band',
                          'parameter_overrides', 'split_group_id', 'source_seed')
                entry = {k: row[k] for k in fields}
                entry['seed'] = row['source_seed']
                catalog.write(compact_json(entry)+'\n')
        if digest.hexdigest() != agent.source_sha256 or set(packed) != selected:
            raise ValueError('Merged archive checksum or split coverage mismatch')
        bundle = dict(retention_by_repeat=packed, actions=ACTIONS, split=split,
                      checkpoint_sha256=agent.checkpoint_sha256, source_sha256=agent.source_sha256)
        (scratch/'probes.json').write_bytes((compact_json(bundle)+'\n').encode())
        for name in ('catalog.jsonl', 'probes.json'):
            path = destination/name
            if path.exists() and path.read_bytes() != (scratch/name).read_bytes():
                raise FileExistsError(f'Different prepared data at {path}')
        for name in ('catalog.jsonl', 'probes.json'):
            path = destination/name
            if not path.exists():
                (scratch/name).replace(path)
    print(f'{split}: {len(selected_bases)} base powders, {len(selected)} surface combinations, '
          f'{len(selected)*18} probe trials; {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, default=COLLECTION)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'data/perception_best.pt')
    parser.add_argument('--split', choices=('train','validation','test'), default='train')
    args = parser.parse_args()
    destination = ROOT/'data' if args.split == 'train' else ROOT/'data'/args.split
    prepare(args.collection, args.checkpoint, args.split, destination)
