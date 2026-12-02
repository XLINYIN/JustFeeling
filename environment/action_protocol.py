"""Decode the normalized continuous action used by the SAC policy.

Two independent policy coordinates set shake speed and inclination.
The environment appends a fixed 5-degree Roll, with no policy Roll output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


SHAKE_MIN_DISTANCE_M = 0.008
SHAKE_MAX_DISTANCE_M = 0.008
SHAKE_MIN_SPEED_FACTOR = 0.1
SHAKE_MAX_SPEED_FACTOR = 0.20
SHAKE_LEVEL_INCLINE_DEGREES = 0.0
# The large-spoon USD points its bowl along local +X.  With the pose
# convention used by the controller, positive pitch therefore lowers the tip.
SHAKE_MAX_DOWNWARD_INCLINE_DEGREES = 15.0


@dataclass(frozen=True)
class DecodedPowderAction:
    """Physical parameters for one Incline-then-Shake policy action."""

    shake_distance_m: float
    shake_speed_factor: float
    shake_incline_degrees: float


PROBE_MIN_SHAKE_DISTANCE_M = 0.002
PROBE_MAX_SHAKE_DISTANCE_M = 0.016
PROBE_MIN_SHAKE_SPEED_FACTOR = 0.10
PROBE_MAX_SHAKE_SPEED_FACTOR = 0.25
PROBE_MAX_INCLINE_DEGREES = 30.0
PROBE_INCLINE_SPEED_FACTOR = 0.15


@dataclass(frozen=True)
class ProbeAction:
    """One physical endpoint probe selected by the perception stage."""

    kind: str
    amplitude: float
    speed_factor: float

    def __post_init__(self) -> None:
        kind = str(self.kind).lower()
        if kind not in {"incline", "shake"}:
            raise ValueError("probe kind must be 'incline' or 'shake'")
        if not np.isfinite(float(self.amplitude)) or float(self.amplitude) < 0.0:
            raise ValueError("probe amplitude must be finite and non-negative")
        if not np.isfinite(float(self.speed_factor)) or float(self.speed_factor) <= 0.0:
            raise ValueError("probe speed_factor must be positive and finite")


def decode_probe_action(action: Sequence[float] | np.ndarray) -> ProbeAction:
    """Decode a normalized ``[kind, amplitude, speed]`` probe vector."""
    values = np.asarray(action, dtype=np.float64).reshape(-1)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("probe action must contain three finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("probe action values must be in [0, 1]")
    if values[0] < 0.5:
        return ProbeAction("incline", float(values[1] * PROBE_MAX_INCLINE_DEGREES), PROBE_INCLINE_SPEED_FACTOR)
    return ProbeAction(
        "shake",
        float(PROBE_MIN_SHAKE_DISTANCE_M + values[1] * (PROBE_MAX_SHAKE_DISTANCE_M - PROBE_MIN_SHAKE_DISTANCE_M)),
        float(PROBE_MIN_SHAKE_SPEED_FACTOR + values[2] * (PROBE_MAX_SHAKE_SPEED_FACTOR - PROBE_MIN_SHAKE_SPEED_FACTOR)),
    )


def decode_powder_action(action: Sequence[float] | np.ndarray) -> DecodedPowderAction:
    """Map a two-coordinate unit-box action to 8 mm, 0.10–0.20 and 0–15°."""
    values = np.asarray(action, dtype=np.float64)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("Expected two finite values: speed_fraction, angle_fraction")
    if np.any(values < 0.) or np.any(values > 1.):
        raise ValueError("Policy action must be in [0, 1]")
    speed, angle = map(float, values)
    return DecodedPowderAction(
        SHAKE_MIN_DISTANCE_M,
        SHAKE_MIN_SPEED_FACTOR + speed * (SHAKE_MAX_SPEED_FACTOR - SHAKE_MIN_SPEED_FACTOR),
        angle * SHAKE_MAX_DOWNWARD_INCLINE_DEGREES,
    )


def action_history(action):
    """Return normalized physical distance, speed and incline after a policy action."""
    decoded = decode_powder_action(action)
    distance_fraction = (decoded.shake_distance_m - PROBE_MIN_SHAKE_DISTANCE_M) / (
        PROBE_MAX_SHAKE_DISTANCE_M - PROBE_MIN_SHAKE_DISTANCE_M
    )
    return [distance_fraction, float(action[0]), float(action[1])]
