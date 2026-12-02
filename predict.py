"""Load the new six-action model; output latent16 and three physical predictions."""
import argparse
import json
from pathlib import Path
import torch
from model import ACTIONS, FeelingTripleEncoder, MODEL_VERSION, FEATURE_NAMES, TARGET_NAMES, selected_features


class PerceptionAgent:
    def __init__(self, checkpoint, device='cpu'):
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        if state.get('model_version')!=MODEL_VERSION or state.get('feature_schema')!=list(FEATURE_NAMES) or state.get('target_names')!=list(TARGET_NAMES):
            raise ValueError('Incompatible perception checkpoint or feature normalization')
        self.model=FeelingTripleEncoder(**state['model_config']).to(device).eval()
        self.model.load_state_dict(state['model_state'],strict=True)
        self.device=device

    @torch.inference_mode()
    def predict(self, observations):
        features=selected_features(observations)
        result=self.model(torch.tensor([features],dtype=torch.float32,device=self.device))
        values=result['physical'][0].cpu().tolist()
        return dict(latent=result['latent'][0].cpu().tolist(),predicted_aor=values[0],
                    powder_dynamic_friction=values[1],spoon_dynamic_friction=values[2],
                    history_count=len(features),model_version=MODEL_VERSION)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--device',default='cpu')
    args=ap.parse_args();obs=json.loads(args.input.read_text(encoding='utf-8-sig'))
    if isinstance(obs,dict):obs=obs['observations']
    print(json.dumps(PerceptionAgent(args.checkpoint,args.device).predict(obs),ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
