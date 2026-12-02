"""Deterministic continuous SAC inference, without importing Isaac Lab."""
from pathlib import Path
import sys
import torch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'weighing')]
from sac_networks import ObservationScaler, SquashedGaussianActor
from ratio_observation import validate_observation
from environment.action_protocol import decode_powder_action
from dataclasses import asdict

class WeighingAgent:
    def __init__(self, checkpoint, device='cpu'):
        # Training snapshots contain optimizer/replay NumPy state: load only
        # locally generated, trusted snapshots. No dependence on the simulator.
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        cfg=state['config']
        if cfg['training_protocol']['termination']['max_actions'] != 10 or state.get('format_version')!=4 or cfg['action_dim']!=2 or cfg['training_protocol']['action']['type']!='continuous_speed_incline_v1':
            raise ValueError('Expected a 0.6 mm continuous-speed/angle weighing checkpoint')
        self.device=torch.device(device)
        self.actor=SquashedGaussianActor(cfg['observation_dim'],2,cfg['actor_hidden_dims']).to(device).eval()
        self.actor.load_state_dict(state['actor'],strict=True)
        self.scaler=ObservationScaler(cfg['mass_reference_kg'],cfg['observation_dim']).to(device)
        self.perception_sha256=cfg['training_protocol']['source_sha256']['perception_checkpoint']

    @torch.inference_mode()
    def act(self, observation):
        obs=validate_observation(observation)
        if obs.shape!=(23,):raise ValueError('Expected one 23-D observation')
        action=self.actor.sample(self.scaler(torch.tensor(obs[None],device=self.device)),deterministic=True,with_log_prob=False).action[0].cpu().numpy()
        return dict(action=action.tolist(), **asdict(decode_powder_action(action)))
