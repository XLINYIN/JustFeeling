from dataclasses import dataclass
import gzip, hashlib, json
from pathlib import Path
import numpy as np
import torch
from perception.model import FeelingTripleEncoder, MODEL_VERSION, ACTIONS, FEATURE_NAMES, TARGET_NAMES, selected_features
AOR_MIN_DEG, AOR_MAX_DEG = 25., 40.
@dataclass(frozen=True)
class LatentResult:
    z: np.ndarray
    aor_deg: float
    history_count: int
    checkpoint_sha256: str
    powder_dynamic_friction: float
    spoon_dynamic_friction: float
class EpisodeLatentProvider:
    latent_dim = 16
    min_history = max_history = 5
    def __init__(self, records, checkpoint, history_count=5, device='cpu'):
        if history_count != 5: raise ValueError('Exactly five probes required')
        self.records_path, self.checkpoint = Path(records), Path(checkpoint)
        self.history_count, self.device = 5, torch.device(device)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if (state.get('model_version') != MODEL_VERSION or state.get('feature_schema') != list(FEATURE_NAMES)
                or state.get('target_names') != list(TARGET_NAMES)):
            raise ValueError('Wrong perception model/schema')
        if hashlib.sha256(self.records_path.read_bytes()).hexdigest() != state['contract']['metadata']['archive_sha256']:
            raise ValueError('Probe archive differs from perception training data')
        self.encoder = FeelingTripleEncoder(**state['model_config']).to(device).eval()
        self.encoder.load_state_dict(state['model_state'], strict=True)
        self.encoder.requires_grad_(False)
        self.checkpoint_sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.records, self._results = {}, {}
        with gzip.open(records, 'rt', encoding='utf8') as handle:
            for line in handle:
                row = json.loads(line); key = row['powder_id']
                if key in self.records: raise ValueError('Duplicate powder id')
                self.records[key] = row
        if len(self.records) != 3600: raise ValueError('Expected full Plate4 3600-combination library')
    @torch.inference_mode()
    def for_powder(self, powder_id):
        key = str(powder_id)
        if key in self._results: return self._results[key]
        # Fixed repeat zero: reproducible per-powder prior without label averaging.
        probes = []
        for p in self.records[key]['probes']:
            if p['repeat_index'] == 0 and (p['shake_speed_factor'], p['incline_deg']) in ACTIONS:
                m0, m1 = p['mass_before_kg'], p['mass_after_kg']
                if not p['valid'] or not 0 <= m1 <= m0 or m0 <= 0: raise ValueError('Invalid probe masses')
                probes.append(dict(p, retention_ratio=m1/m0))
        features = selected_features(probes)
        prediction = self.encoder(torch.tensor([features], dtype=torch.float32, device=self.device))
        z = prediction['latent'][0].cpu().numpy().copy()
        v = prediction['physical'][0].cpu().tolist()
        if z.shape != (16,) or not np.isfinite(z).all(): raise ValueError('Invalid latent')
        result = LatentResult(z,v[0],5,self.checkpoint_sha256,v[1],v[2]); self._results[key] = result
        return result
    def batch(self, powder_ids):
        rows = [self.for_powder(key) for key in powder_ids]
        return np.stack([r.z for r in rows]), np.full(len(rows),5,dtype=np.int64)
def zero_latents(count, latent_dim=16):
    return np.zeros((count,latent_dim),dtype=np.float32),np.zeros(count,dtype=np.int64)
