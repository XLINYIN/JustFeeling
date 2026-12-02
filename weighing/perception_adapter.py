"""Resolve reproducible six-action powder priors with the pinned frozen encoder."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from perception.inference import PerceptionAgent
from perception.model import ACTIONS

AOR_MIN_DEG, AOR_MAX_DEG = 20., 45.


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
    min_history = max_history = len(ACTIONS)

    def __init__(self, records, checkpoint, history_count=6, device='cpu'):
        if history_count != len(ACTIONS):
            raise ValueError('One observation per probe action is required')
        self.agent = PerceptionAgent(checkpoint, device=device)
        packed = json.loads(Path(records).read_bytes())
        if (packed['checkpoint_sha256'] != self.agent.checkpoint_sha256 or
                packed['source_sha256'] != self.agent.source_sha256 or
                packed['actions'] != [list(a) for a in ACTIONS]):
            raise ValueError('Probe archive, actions or perception weights differ')
        self.records = packed['retention_by_repeat']
        if set(self.records) != set(self.agent.split[packed['split']]['powder_ids']):
            raise ValueError('Powder IDs differ from the expected checkpoint split')
        self.checkpoint_sha256 = self.agent.checkpoint_sha256
        self.history_count = history_count
        self._results = {}

    def for_powder(self, powder_id, repeat_index=0):
        if repeat_index not in (0, 1, 2):
            raise ValueError('Probe repeat must be 0, 1 or 2')
        key = (str(powder_id), repeat_index)
        if key not in self._results:
            ratios = self.records[key[0]][repeat_index]
            rows = [dict(incline_deg=angle, shake_mm=8., shake_speed_factor=speed, retention_ratio=ratio)
                    for (speed, angle), ratio in zip(ACTIONS, ratios, strict=True)]
            result = self.agent.predict(rows)
            z = np.asarray(result['latent'], dtype=np.float32)
            z.setflags(write=False)
            self._results[key] = LatentResult(
                z, result['predicted_aor'], self.history_count, self.checkpoint_sha256,
                result['powder_dynamic_friction'], result['spoon_dynamic_friction'])
        return self._results[key]

    def batch(self, powder_ids, repeat_index=0):
        rows = [self.for_powder(key, repeat_index) for key in powder_ids]
        return np.stack([r.z for r in rows]), np.full(len(rows), self.history_count, dtype=np.int64)
