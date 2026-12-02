"""Infer the large-spoon powder prior from six physical or normalized probe records."""
import hashlib
from pathlib import Path

import torch

from .model import FEATURE_NAMES, MODEL_VERSION, TARGET_NAMES, FeelingTripleEncoder, selected_features


class PerceptionAgent:
    def __init__(self, checkpoint, device='cpu'):
        path = Path(checkpoint)
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state['model_version'] != MODEL_VERSION or
                state['feature_schema'] != list(FEATURE_NAMES) or
                state['target_names'] != list(TARGET_NAMES)):
            raise ValueError('Expected six-action large-spoon perception weights')
        self.checkpoint_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.source_sha256 = state['contract']['metadata']['archive_sha256']
        self.split = state['split']
        self.device = torch.device(device)
        self.model = FeelingTripleEncoder(**state['model_config'])
        self.model.load_state_dict(state['model_state'], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, observations):
        features = selected_features(observations)
        tensor = torch.tensor([features], dtype=torch.float32, device=self.device)
        result = self.model(tensor)
        latent = result['latent'][0].cpu()
        physical = result['physical'][0].cpu()
        if not torch.isfinite(latent).all() or not torch.isfinite(physical).all():
            raise ValueError('Nonfinite perception prediction')
        return dict(latent=latent.tolist(), predicted_aor=physical[0].item(),
                    powder_dynamic_friction=physical[1].item(), spoon_dynamic_friction=physical[2].item(),
                    history_count=len(features), perception_sha256=self.checkpoint_sha256,
                    model_version=MODEL_VERSION)
