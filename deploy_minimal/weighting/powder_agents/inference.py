"""23-D normalized state -> deterministic [speed_mode, angle_fraction]."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from ._actor import HybridActor
from ._networks import ObservationScaler

PERCEPTION_SOURCE_SHA256 = '624cc51da4588667ca447ce8313c008e6b7fabe8ef76ed0d2ccb62ea0ca3a84a'
PERCEPTION_VERSION = 'feeling_set_v2_five_probe_lowangle_aor_dynamic_pair_v1'
EXPORT_FORMAT = 'powder_hybrid_actor_inference_v1'


def decode_action(action):
    a = np.asarray(action, dtype=np.float64)
    if a.shape != (2,) or not np.isfinite(a).all() or a[0] not in (0., 1.) or not 0 <= a[1] <= 1:
        raise ValueError('Expected [mode=0/1, angle_fraction in [0,1]]')
    return dict(shake_distance_m=.008, shake_speed_factor=.1 if a[0] == 0 else .15,
                shake_incline_degrees=float(15*a[1] if a[0] == 0 else 10*a[1]))


def validate_observation(observation):
    a = np.asarray(observation, dtype=np.float32)
    if a.ndim not in (1, 2) or a.shape[-1] != 23 or not a.size or not np.isfinite(a).all():
        raise ValueError('Expected finite (23,) or (N,23) observation')
    if np.any(a[..., 0] < -1e-6) or np.any(a[..., 1] < -1e-6) or np.any(a[..., 1] > 1+1e-6):
        raise ValueError('Invalid current/target mass ratio')
    if np.any(a[..., 3:6] < 0) or np.any(a[..., 3:6] > 1):
        raise ValueError('History channels must be in [0,1]')
    index = a[..., -1]*10
    if np.any(index < 1) or np.any(index > 10) or not np.allclose(index, np.rint(index), atol=1e-6, rtol=0):
        raise ValueError('Next requested action index must be 1..10, divided by10')
    a = a.copy()
    a[..., 0] = np.maximum(a[..., 0], 0)
    a[..., 1] = np.clip(a[..., 1], 0, 1)
    return a


def build_observation(*, current_mass_ratio, target_mass_ratio, latent,
                      last_mass_change_ratio=0., last_action=None, requested_action_index=1):
    """Legacy change argument means DROP/M0. last_action is the Hybrid pair."""
    z = np.asarray(latent, dtype=np.float32)
    if z.shape != (16,):
        raise ValueError('Expected latent16 from the paired five-probe encoder')
    index = float(requested_action_index)
    if not math.isfinite(index) or not index.is_integer() or not 1 <= index <= 10:
        raise ValueError('requested_action_index must be an integer in [1,10]')
    history = [0., 0., 0.]
    if last_action is not None:
        physical = decode_action(last_action)
        history = [6/14, float(last_action[0]), physical['shake_incline_degrees']/20]
    return validate_observation(np.concatenate((
        [current_mass_ratio, target_mass_ratio, last_mass_change_ratio], history, z, [index/10])))


def build_observation_from_masses(*, current_mass, target_mass, reference_mass, latent,
                                 previous_mass=None, last_action=None, requested_action_index=1):
    """All masses in one unit; current/target refer to powder ON THE SPOON."""
    m0, current, target = map(float, (reference_mass, current_mass, target_mass))
    previous = current if previous_mass is None else float(previous_mass)
    if not all(math.isfinite(v) for v in (m0, current, target, previous)) or m0 <= 0 or min(current, target, previous) < 0:
        raise ValueError('Expected positive M0 and finite nonnegative spoon masses')
    return build_observation(current_mass_ratio=current/m0, target_mass_ratio=target/m0,
                             last_mass_change_ratio=(previous-current)/m0, latent=latent,
                             last_action=last_action, requested_action_index=requested_action_index)


def load_latent_file(filename):
    data = json.loads(Path(filename).read_text(encoding='utf-8-sig'))
    if (not isinstance(data, dict) or data.get('perception_source_sha256') != PERCEPTION_SOURCE_SHA256
            or data.get('history_count') != 5 or data.get('model_version') != PERCEPTION_VERSION):
        raise ValueError('Regenerate FeelingResult.json with this package: latents from a different encoder or probe set are incompatible')
    z = np.asarray(data.get('latent'), dtype=np.float32)
    if z.shape != (16,) or not np.isfinite(z).all():
        raise ValueError('Expected 16 finite latent values')
    return z.copy()


class WeighingAgent:
    def __init__(self, checkpoint=None, device='cpu'):
        path = Path(checkpoint) if checkpoint else Path(__file__).resolve().parents[1]/'models/weighing_actor.pt'
        if not path.is_file():
            raise FileNotFoundError('Missing deployment actor checkpoint: '+str(path))
        state = torch.load(path, map_location='cpu', weights_only=True)
        cfg = state['config']; p = cfg['training_protocol']
        if (state.get('format') != EXPORT_FORMAT or cfg['observation_dim'] != 23 or cfg['action_dim'] != 2
                or cfg['mass_reference_kg'] != 1 or p['schema_version'] != 11
                or p['action']['type'] != 'categorical_speed_conditional_angle_v1'
                or p['action']['shake_distance_mm'] != 8 or p['action']['speed_factor'] != [.1, .15]
                or p['action']['incline_degrees_by_mode'] != [[0., 15.], [0., 10.]]
                or p['target']['ratio_min'] != .1 or p['target']['ratio_max'] != .6
                or p['target']['success_tolerance'] != .02
                or p['target']['quantity'] != 'mass_remaining_on_spoon'
                or p['observation']['error_basis'] != 'reset_initial_mass'
                or p['termination'] != {'type':'action_budget','max_actions':10}
                or p['source_sha256']['perception_checkpoint'] != PERCEPTION_SOURCE_SHA256):
            raise ValueError('Checkpoint does not match the Hybrid8mm ten-action drop20 deployment')
        self.device = torch.device(device)
        self.model = HybridActor(23, 2, cfg['actor_hidden_dims']).to(device).eval()
        self.model.load_state_dict(state['actor'], strict=True)
        self.model.requires_grad_(False)
        self.scaler = ObservationScaler(1., 23).to(device)
        self.source = state['source']

    @torch.inference_mode()
    def act(self, observation, deterministic=True):
        if deterministic is not True:
            raise ValueError('Deployment uses deterministic actions only')
        values = validate_observation(observation)
        tensor = torch.as_tensor(values.reshape(-1,23), device=self.device)
        result = self.model.sample(self.scaler(tensor), deterministic=True, with_log_prob=False).action.cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise RuntimeError('Nonfinite action')
        return result[0] if values.ndim == 1 else result
