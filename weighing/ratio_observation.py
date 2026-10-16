"""The fixed eight-dimensional AoR-observation contract."""

from __future__ import annotations

import numpy as np


OBSERVATION_DIM = 8
OBSERVATION_FIELDS = (
    "current_mass_ratio",
    "target_mass_ratio",
    "last_action_mass_change_ratio",
    "predicted_aor_normalized_15_50",
    "last_shake_amplitude",
    "last_shake_speed",
    "last_shake_incline",
    "last_roll_amplitude",
)


def ratio_observation_dim() -> int:
    """Return the fixed policy input dimension."""

    return OBSERVATION_DIM


def validate_observation(observation: np.ndarray) -> np.ndarray:
    """Validate already-normalized policy observations without rescaling."""

    values = np.asarray(observation, dtype=np.float32)
    if values.shape[-1] != OBSERVATION_DIM:
        raise ValueError(
            f"observation must end in {OBSERVATION_DIM} channels, got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("observation must contain only finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("observation values must be in [0, 1]")
    return values.astype(np.float32, copy=False)
