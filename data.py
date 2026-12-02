"""Frozen Plate4 data, source-group-isolated splits, and single-repeat views."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np
from model import ACTIONS, FEATURE_NAMES, TARGET_NAMES, TARGET_MIN, TARGET_MAX


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass
class Example:
    powder_id: str
    base_powder_id: str
    group_id: str
    aor_bin: str
    observations: np.ndarray
    targets: np.ndarray


def load_data(archive, metadata_path):
    meta = json.loads(Path(metadata_path).read_text())
    if file_hash(archive) != meta['output_sha256'] or meta['status'] != 'complete' or meta['valid_trials'] != 108000:
        raise ValueError('Dataset checksum or completion contract failed')
    examples, seen = [], set()
    with open(archive, 'rt', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if len(row['probes']) != 18 or row['dataset_version'] != 'plate4_d0p6_large_spoon_shake8_six_nohold_v1':
                raise ValueError('Unexpected probe count or protocol')
            pid = row['powder_id']
            if pid in seen:
                raise ValueError('Duplicate powder ID')
            seen.add(pid)
            params = row['parameter_overrides']
            targets = np.array([row['aor_deg'], params['dynamic_friction'], params['contact_surface_dynamic_friction']], dtype=np.float32)
            if not np.isfinite(targets).all() or not np.all(targets >= TARGET_MIN) or not np.all(targets <= TARGET_MAX):
                raise ValueError('Target outside fixed physical design bounds')
            groups = defaultdict(list)
            for p in row['probes']:
                action = (p['shake_speed_factor'], p['incline_deg'])
                if action in ACTIONS:
                    groups[action].append(p)
            if set(groups) != set(ACTIONS):
                raise ValueError('Missing six-probe action')
            obs = []
            for action in ACTIONS:
                probes = sorted(groups[action], key=lambda p: p['repeat_index'])
                if [p['repeat_index'] for p in probes] != [0, 1, 2]:
                    raise ValueError('Expected three distinct repeats per action')
                records = []
                for p in probes:
                    m0, m1 = p['mass_before_kg'], p['mass_after_kg']
                    if not p['valid'] or p['shake_mm'] != 8 or not all(math.isfinite(x) for x in (m0,m1)) or not 0 <= m1 <= m0 + 1e-9 or m0 <= 0:
                        raise ValueError('Invalid probe masses or action')
                    ratio = m1/m0
                    if not math.isclose(ratio,p['retention_ratio_raw'],abs_tol=1e-10):
                        raise ValueError('Inconsistent retention')
                    seed_text = f"20261116:refill:{row['base_powder_id']}:{p['repeat_index']}"
                    if p['refill_seed'] != int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'big') % (2**63-1):
                        raise ValueError('Unexpected refill seed')
                    records.append([p['incline_deg']/30., 6./14., (p['shake_speed_factor']-.1)/.15, min(1.,ratio)])
                obs.append(records)
            examples.append(Example(pid,row['base_powder_id'],row['split_group_id'],row['aor_bin_deg'],
                                    np.asarray(obs,dtype=np.float32),targets))
    examples.sort(key=lambda r:r.powder_id)
    if len(examples) != 6000 or len({r.base_powder_id for r in examples}) != 2000:
        raise ValueError('Expected full 6000-combination / 2000-base library')
    return examples, dict(archive_sha256=meta['output_sha256'], merged_source_sha256=meta['output_sha256'],
                          combinations=len(examples),base_powders=2000,repeats_per_action=3,selected_trials=len(examples)*18,
                          features=list(FEATURE_NAMES),targets=list(TARGET_NAMES),actions=list(ACTIONS))


def grouped_split(rows, seed=20261116):
    groups = defaultdict(list)
    for r in rows: groups[r.group_id].append(r)
    strata = defaultdict(list)
    for gid, rs in groups.items():
        if len({r.base_powder_id for r in rs}) != 1 or len(rs) != 3 or len({r.aor_bin for r in rs}) != 1:
            raise ValueError('Unexpected source-group structure; cannot split source families independently')
        strata[rs[0].aor_bin].append(gid)
    rng=random.Random(seed); sets={k:[] for k in ('train','validation','test')}
    for name,gids in sorted(strata.items()):
        gids=sorted(gids); rng.shuffle(gids)
        n=len(gids); nv=round(n*.2); nt=round(n*.2)
        for key,chosen in [('validation',gids[:nv]),('test',gids[nv:nv+nt]),('train',gids[nv+nt:])]:
            sets[key].extend(r for gid in chosen for r in groups[gid])
    split={k:dict(powder_ids=[r.powder_id for r in v],base_powder_ids=sorted({r.base_powder_id for r in v}),
                  source_group_ids=sorted({r.group_id for r in v}),aor_bins=dict(Counter(r.aor_bin for r in v))) for k,v in sets.items()}
    for field in ('powder_ids','base_powder_ids','source_group_ids'):
        flattened=[x for s in split.values() for x in s[field]]
        if len(set(flattened)) != len(flattened): raise AssertionError('Split leakage')
    return sets,split


def make_views(rows, rng, views=2):
    """Two views use distinct repeats for each action; each view contains six probes."""
    if not 1 <= views <= 3: raise ValueError('Expected 1..3 distinct repeat views')
    obs=np.stack([r.observations for r in rows])
    # Independent repeat assignment per action; no labels or physical parameters in features.
    choices=np.argsort(rng.random((len(rows),len(ACTIONS),3)),axis=-1)[...,:views]
    selected=np.take_along_axis(obs,choices[...,None],axis=2).transpose(0,2,1,3).copy()
    targets=np.stack([r.targets for r in rows])
    return selected,targets
