"""Frozen Feeling dual-target adapter, exact six-action 2--16 mm protocol."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from perception.feeling_dual import FeelingDualEncoder, SELECTED_PAIRS
from perception.feature_normalization import MODEL_VERSION, FEATURE_NAMES, INPUT_NORMALIZATION

AOR_MIN_DEG = 25.0
AOR_MAX_DEG = 45.0

@dataclass(frozen=True)
class LatentResult:
    z: np.ndarray
    aor_deg: float
    history_count: int
    checkpoint_sha256: str
    spoon_static_friction: float

class EpisodeLatentProvider:
    latent_dim = 16
    min_history = max_history = 6

    def __init__(self, records, checkpoint, history_count=6, device="cpu"):
        if int(history_count) != 6:
            raise ValueError("Feeling dual requires exactly six action observations")
        self.records_path = Path(records)
        self.checkpoint = Path(checkpoint)
        self.history_count = 6
        self.device = torch.device(device)
        payload = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        if payload.get("model_version") != MODEL_VERSION or tuple(payload.get("feature_schema", [])) != FEATURE_NAMES:
            raise ValueError("incompatible Feeling model version/feature schema")
        if payload.get("input_normalization") != INPUT_NORMALIZATION:
            raise ValueError("Feeling normalization must be shake2_16 / incline0_30")
        if payload.get("source_sha256") != hashlib.sha256(self.records_path.read_bytes()).hexdigest():
            raise ValueError("perception records differ from the trained checkpoint dataset")
        cfg = payload["model_config"]
        if (cfg["aor_min_deg"], cfg["aor_max_deg"], cfg["latent_dim"]) != (25.,45.,16):
            raise ValueError("unexpected latent dimension or AoR bounds")
        self.encoder = FeelingDualEncoder(**cfg).to(self.device).eval()
        self.encoder.load_state_dict(payload["model_state"], strict=True)
        self.encoder.requires_grad_(False)
        self.checkpoint_sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.records = {}
        self._results = {}
        for line in self.records_path.read_text(encoding="utf8").splitlines():
            if not line.strip(): continue
            row = json.loads(line); key = str(row["powder_id"])
            if key in self.records: raise ValueError("duplicate powder id")
            if row.get("contact_friction", {}).get("model") != "independent-powder-spoon-friction-v1":
                raise ValueError("legacy contact data cannot be used")
            self.records[key] = row
        if not self.records: raise ValueError("empty perception dataset")

    def for_powder(self, powder_id):
        key = str(powder_id)
        if key in self._results: return self._results[key]
        row = self.records[key]
        # A fixed measured repeat per action makes the per-powder latent
        # reproducible across checkpoint resumes. Never average labels/latents.
        selected = {}
        for probe in row["probes"]:
            if probe["repeat_index"] != 0: continue
            pair = (float(probe["incline_deg"]), float(probe["shake_mm"]))
            if pair in selected: raise ValueError("duplicate selected action")
            selected[pair] = probe
        if set(selected) != set(SELECTED_PAIRS): raise ValueError("missing/unknown Feeling action")
        prediction = self.encoder.predict_selected([selected[pair] for pair in SELECTED_PAIRS])
        z = np.asarray(prediction["latent"], dtype=np.float32)
        if z.shape != (16,) or not np.isfinite(z).all(): raise ValueError("invalid latent")
        result = LatentResult(z, prediction["aor_deg"], 6, self.checkpoint_sha256, prediction["spoon_static_friction"])
        self._results[key] = result
        return result

    def batch(self, powder_ids):
        results = [self.for_powder(key) for key in powder_ids]
        return np.stack([r.z for r in results]).astype(np.float32), np.array([6]*len(results), dtype=np.int64)

def zero_latents(count, latent_dim=16):
    return np.zeros((count,latent_dim),dtype=np.float32), np.zeros(count,dtype=np.int64)
