"""23-D policy state: six task channels, latent16, requested action index / 10."""
from __future__ import annotations
import numpy as np
import torch

LATENT_DIM = 16
OBSERVATION_DIM = 23
OBSERVATION_FIELDS = (
    "current_mass_ratio", "target_mass_ratio", "last_action_mass_drop_ratio",
    "last_shake_amplitude", "last_shake_speed", "last_shake_incline",
    "latent_z_16", "requested_action_index_ratio_10",
)

def ratio_observation_dim(latent_dim=LATENT_DIM, include_logvar=False, include_history_count=True):
    # Legacy keyword remains accepted by callers; probe count is never an input.
    if latent_dim != LATENT_DIM or include_logvar:
        raise ValueError("requires frozen latent16 without logvar")
    return OBSERVATION_DIM

class RatioObservationBuilder:
    def __init__(self, initial_mass_kg=None, latent_dim=LATENT_DIM, include_logvar=False,
                 include_history_count=True, history_count=6):
        self.latent_dim = latent_dim
        ratio_observation_dim(latent_dim, include_logvar, include_history_count)

    @property
    def observation_dim(self):
        return OBSERVATION_DIM

    def __call__(self, raw_observation, latent_z, latent_logvar=None, history_count=None):
        if latent_logvar is not None:
            raise ValueError("logvar is not part of this observation")
        raw = np.asarray(raw_observation, dtype=np.float32)
        z = np.asarray(latent_z, dtype=np.float32)
        if raw.shape[-1] != 8 or z.shape != raw.shape[:-1] + (16,):
            raise ValueError("expected raw8 and matching latent16")
        # raw = [current/M0, target/M0, drop/M0, AoR, action3, next index/10].
        return validate_observation(np.concatenate((raw[..., :3], raw[..., 4:7], z, raw[..., 7:8]), axis=-1))

def validate_observation(observation):
    values = np.asarray(observation, dtype=np.float32)
    if values.shape[-1] != OBSERVATION_DIM or not np.isfinite(values).all():
        raise ValueError("observation must be finite with final dimension 23")
    values = values.copy()
    if np.any(values[..., 0] < -1.e-6):
        raise ValueError("current mass ratio must be nonnegative")
    if np.any(values[..., 1] < -1.e-6) or np.any(values[..., 1] > 1. + 1.e-6):
        raise ValueError("target ratio must be in [0, 1]")
    values[..., 0] = np.maximum(values[..., 0], 0.)
    values[..., 1] = np.clip(values[..., 1], 0., 1.)
    if np.any(values[..., 3:6] < 0.) or np.any(values[..., 3:6] > 1.):
        raise ValueError("action history must be in [0, 1]")
    index = values[..., -1] * 10.
    if np.any(index < 1.) or np.any(index > 10.) or not np.allclose(index, np.rint(index), atol=1.e-6, rtol=0):
        raise ValueError("requested action index must be one of 0.1, 0.2, ..., 1.0")
    # Preserve measured negative drop as evidence of a mass-increase anomaly;
    # the environment/worker flags it explicitly rather than silently clipping.
    return values

def torch_ratio_observation(raw_observation, latent_z, latent_logvar=None, history_count=None):
    if latent_logvar is not None or raw_observation.shape[-1] != 8 or latent_z.shape != raw_observation.shape[:-1] + (16,):
        raise ValueError("expected raw8 and matching latent16 without logvar")
    return torch.cat((raw_observation[..., :3], raw_observation[..., 4:7], latent_z, raw_observation[..., 7:8]), dim=-1)
