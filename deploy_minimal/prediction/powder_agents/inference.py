"""Five probe records -> latent16, AoR and two dynamic friction estimates."""
from pathlib import Path
import hashlib
import torch
from ._perception import FeelingTripleEncoder, MODEL_VERSION, FEATURE_NAMES, TARGET_NAMES, selected_features

PERCEPTION_SOURCE_SHA256 = '624cc51da4588667ca447ce8313c008e6b7fabe8ef76ed0d2ccb62ea0ca3a84a'


class PerceptionAgent:
    def __init__(self, checkpoint=None, device='cpu'):
        path = Path(checkpoint) if checkpoint else Path(__file__).resolve().parents[1]/'models/perception.pt'
        self.source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.source_sha256 != PERCEPTION_SOURCE_SHA256:
            raise ValueError('This weighing policy requires the paired five-probe encoder')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state.get('model_version') != MODEL_VERSION or state.get('feature_schema') != list(FEATURE_NAMES)
                or state.get('target_names') != list(TARGET_NAMES)):
            raise ValueError('Incompatible perception schema')
        self.device = torch.device(device)
        self.model = FeelingTripleEncoder(**state['model_config']).to(device).eval()
        self.model.load_state_dict(state['model_state'], strict=True)
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def predict(self, observations):
        features = selected_features(observations)
        out = self.model(torch.tensor([features], dtype=torch.float32, device=self.device))
        latent = out['latent'][0].cpu().tolist()
        values = out['physical'][0].cpu().tolist()
        return dict(latent=latent, predicted_aor=values[0], powder_dynamic_friction=values[1],
                    spoon_dynamic_friction=values[2], history_count=5, model_version=MODEL_VERSION,
                    perception_source_sha256=self.source_sha256)

    def infer_features(self, features):
        return self.predict(features)
