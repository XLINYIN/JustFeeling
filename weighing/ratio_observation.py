"""Build the fixed 24-D latent-observation contract."""

from __future__ import annotations

import numpy as np
import torch


LATENT_DIM = 16
HISTORY_NORMALIZER = 15.0
OBSERVATION_DIM = 3 + 4 + LATENT_DIM + 1
OBSERVATION_FIELDS = (
    "current_mass_ratio",
    "target_mass_ratio",
    "last_action_mass_change_ratio",
    "last_shake_amplitude",
    "last_shake_speed",
    "last_shake_incline",
    "last_roll_amplitude",
    "latent_z_16",
    "history_count_ratio_15",
)


def ratio_observation_dim(
    latent_dim: int = LATENT_DIM,
    include_logvar: bool = False,
    include_history_count: bool = True,
) -> int:
    """Return the latent observation dimension used by the legacy API."""

    return 7 + int(latent_dim) * (2 if include_logvar else 1) + int(
        include_history_count
    )


def _task_channels(raw_observation: np.ndarray) -> np.ndarray:
    values = np.asarray(raw_observation, dtype=np.float32)
    if values.shape[-1] != 8:
        raise ValueError("raw observation must end in 8 channels")
    # The parallel environment already returns normalized ratios.  Drop its
    # AoR channel and retain current/target/last-loss plus the four actions.
    return np.concatenate((values[..., 0:3], values[..., 4:8]), axis=-1)


class RatioObservationBuilder:
    """Append frozen latent_z and normalized history count to raw task state."""

    def __init__(
        self,
        initial_mass_kg: float | None = None,
        latent_dim: int = LATENT_DIM,
        include_logvar: bool = False,
        include_history_count: bool = True,
        history_count: int = 15,
    ):
        del initial_mass_kg  # retained only for source compatibility
        self.latent_dim = int(latent_dim)
        self.include_logvar = bool(include_logvar)
        self.include_history_count = bool(include_history_count)
        self.history_count = int(history_count)
        if self.latent_dim != LATENT_DIM:
            raise ValueError("the latent observation requires latent_dim=16")
        if not 0 <= self.history_count <= 30:
            raise ValueError("history_count must be in [0, 30]")

    @property
    def observation_dim(self) -> int:
        return ratio_observation_dim(
            self.latent_dim, self.include_logvar, self.include_history_count
        )

    def __call__(
        self,
        raw_observation,
        latent_z,
        latent_logvar=None,
        history_count: int | None = None,
    ) -> np.ndarray:
        task = _task_channels(raw_observation)
        z = np.asarray(latent_z, dtype=np.float32)
        if z.shape[-1] != self.latent_dim:
            raise ValueError("latent_z has the wrong dimension")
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
            if not 0 <= count <= 30:
                raise ValueError("history_count must be in [0, 30]")
            count_value = np.full(
                task.shape[:-1] + (1,),
                count / HISTORY_NORMALIZER,
                dtype=np.float32,
            )
            pieces.append(count_value)
        result = np.concatenate(pieces, axis=-1)
        return validate_observation(result)


def validate_observation(observation: np.ndarray) -> np.ndarray:
    """Validate finite 24-D observations; latent channels are not clipped."""

    values = np.asarray(observation, dtype=np.float32)
    if values.shape[-1] != OBSERVATION_DIM:
        raise ValueError(
            f"observation must end in {OBSERVATION_DIM} channels, got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("observation must contain only finite values")
    task = values[..., :7]
    history = values[..., -1]
    if np.any(task < 0.0) or np.any(task > 1.0):
        raise ValueError("mass/action observation channels must be in [0, 1]")
    if np.any(history < 0.0) or np.any(history > 1.0):
        raise ValueError("history count channel must be in [0, 1]")
    return values.astype(np.float32, copy=False)


def torch_ratio_observation(
    raw_observation: torch.Tensor,
    latent_z: torch.Tensor,
    latent_logvar: torch.Tensor | None = None,
    history_count: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch equivalent used by external latent-policy callers."""

    if raw_observation.shape[-1] != 8:
        raise ValueError("raw observation must end in 8 channels")
    if latent_z.shape[-1] != LATENT_DIM:
        raise ValueError("latent_z must have final dimension 16")
    task = torch.cat((raw_observation[..., 0:3], raw_observation[..., 4:8]), dim=-1)
    parts = [task, latent_z]
    if latent_logvar is not None:
        parts.append(latent_logvar)
    if history_count is not None:
        parts.append(history_count.reshape(*history_count.shape, 1) / HISTORY_NORMALIZER)
    return torch.cat(parts, dim=-1)
