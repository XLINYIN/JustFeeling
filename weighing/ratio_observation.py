"""Build a ratio plus frozen perception latent observation."""
from __future__ import annotations

import numpy as np
import torch


class RatioObservationBuilder:
    """Convert the environment state into the weighing policy observation.

    The environment's legacy eight channels contain an AoR field.  The
    weighing agent never receives that field.  It receives normalized current
    and target mass, the four previous action parameters, the frozen
    deterministic perception latent, and the number of endpoint probes used to create it.
    """

    def __init__(self, initial_mass_kg: float, latent_dim: int = 16,
                 include_logvar: bool = False, include_history_count: bool = True,
                 history_count: int = 0):
        if not np.isfinite(initial_mass_kg) or initial_mass_kg <= 0.0:
            raise ValueError("initial_mass_kg must be positive")
        self.initial_mass_kg = float(initial_mass_kg)
        self.latent_dim = int(latent_dim)
        self.include_logvar = bool(include_logvar)
        self.include_history_count = bool(include_history_count)
        self.history_count = int(history_count)
        if not 0 <= self.history_count <= 12:
            raise ValueError("history_count must be in [0, 12]")

    @property
    def observation_dim(self) -> int:
        return ratio_observation_dim(
            self.latent_dim, self.include_logvar, self.include_history_count
        )

    def __call__(self, legacy_observation, latent_z, latent_logvar=None,
                 history_count: int | None = None):
        values = np.asarray(legacy_observation, dtype=np.float32)
        if values.shape[-1] != 8:
            raise ValueError("legacy observation must end in 8 channels")
        z = np.asarray(latent_z, dtype=np.float32)
        if z.shape[-1] != self.latent_dim:
            raise ValueError("latent_z has the wrong dimension")
        current = values[..., 0]
        target = values[..., 1]
        task = np.concatenate((
            (current / self.initial_mass_kg)[..., None],
            (target / self.initial_mass_kg)[..., None],
            ((current - target) / self.initial_mass_kg)[..., None],
            values[..., 4:8],
        ), axis=-1)
        pieces = [task, z]
        if self.include_logvar:
            if latent_logvar is None:
                raise ValueError("latent_logvar is required when include_logvar=True")
            logvar = np.asarray(latent_logvar, dtype=np.float32)
            if logvar.shape != z.shape:
                raise ValueError("latent_logvar must match latent_z")
            pieces.append(logvar)
        if self.include_history_count:
            count = self.history_count if history_count is None else int(history_count)
            if not 0 <= count <= 12:
                raise ValueError("history_count must be in [0, 12]")
            count_value = np.full(values.shape[:-1] + (1,), count / 12.0, dtype=np.float32)
            pieces.append(count_value)
        result = np.concatenate(pieces, axis=-1)
        return np.nan_to_num(result, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def ratio_observation_dim(latent_dim: int = 16, include_logvar: bool = False,
                          include_history_count: bool = True) -> int:
    return 7 + latent_dim * (2 if include_logvar else 1) + int(include_history_count)


def torch_ratio_observation(legacy_observation: torch.Tensor, initial_mass_kg: float,
                            latent_z: torch.Tensor, latent_logvar: torch.Tensor | None = None,
                            history_count: torch.Tensor | None = None):
    if legacy_observation.shape[-1] != 8:
        raise ValueError("legacy observation must end in 8 channels")
    current = legacy_observation[..., 0]
    target = legacy_observation[..., 1]
    task = torch.cat(((current / initial_mass_kg).unsqueeze(-1),
                      (target / initial_mass_kg).unsqueeze(-1),
                      ((current - target) / initial_mass_kg).unsqueeze(-1),
                      legacy_observation[..., 4:8]), dim=-1)
    parts = [task, latent_z]
    if latent_logvar is not None:
        parts.append(latent_logvar)
    if history_count is not None:
        parts.append(history_count.reshape(*history_count.shape, 1) / 12.0)
    return torch.cat(parts, dim=-1)
