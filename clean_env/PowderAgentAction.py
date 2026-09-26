"""Decode the normalized continuous action used by the SAC policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


SHAKE_MIN_DISTANCE_M = 0.002
SHAKE_MAX_DISTANCE_M = 0.015
SHAKE_MIN_SPEED_FACTOR = 0.1
SHAKE_MAX_SPEED_FACTOR = 0.25
SHAKE_LEVEL_INCLINE_DEGREES = 0.0
# The large-spoon USD points its bowl along local +X.  With the pose
# convention used by the controller, positive pitch therefore lowers the tip.
SHAKE_MAX_DOWNWARD_INCLINE_DEGREES = 30.0
ROLL_MAX_AMPLITUDE_DEGREES = 15.0


@dataclass(frozen=True)
class DecodedPowderAction:
    """Physical parameters for one Roll-then-Shake policy action."""

    shake_distance_m: float
    shake_speed_factor: float
    shake_incline_degrees: float
    roll_amplitude_degrees: float


def decode_powder_action(
    action: Sequence[float] | np.ndarray,
) -> DecodedPowderAction:
    """Map four normalized SAC outputs to physical parameters.

    The input order is ``[shake_amplitude, shake_speed, shake_incline,
    roll_amplitude]``. Shake displacement is negative along the spoon's X
    axis; ``shake_distance_m`` stores its positive magnitude. Incline maps
    from level (0 degrees) to 30 degrees tip-down (+30 degrees), preventing
    upward-inclined Shake actions.
    """
    values = np.asarray(action, dtype=np.float64)
    if values.shape != (4,):
        raise ValueError(
            "continuous powder action must have shape (4,), "
            f"received {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("continuous powder action must contain finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("continuous powder action values must be in [0, 1]")

    shake_amplitude, shake_speed, shake_incline, roll_amplitude = values
    return DecodedPowderAction(
        shake_distance_m=float(
            SHAKE_MIN_DISTANCE_M
            + shake_amplitude
            * (SHAKE_MAX_DISTANCE_M - SHAKE_MIN_DISTANCE_M)
        ),
        shake_speed_factor=float(
            SHAKE_MIN_SPEED_FACTOR
            + shake_speed
            * (
                SHAKE_MAX_SPEED_FACTOR - SHAKE_MIN_SPEED_FACTOR
            )
        ),
        shake_incline_degrees=float(
            SHAKE_LEVEL_INCLINE_DEGREES
            + shake_incline
            * SHAKE_MAX_DOWNWARD_INCLINE_DEGREES
        ),
        roll_amplitude_degrees=float(
            roll_amplitude * ROLL_MAX_AMPLITUDE_DEGREES
        ),
    )
