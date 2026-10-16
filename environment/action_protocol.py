"""Decode the normalized continuous action used by the SAC policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


SHAKE_MIN_DISTANCE_M = 0.002
# Endpoint-probe limits.  Keep these unchanged: the perception protocol is
# intentionally independent from the weighing policy action space.
SHAKE_MAX_DISTANCE_M = 0.015
SHAKE_MIN_SPEED_FACTOR = 0.1
SHAKE_MAX_SPEED_FACTOR = 0.25
SHAKE_LEVEL_INCLINE_DEGREES = 0.0
# The large-spoon USD points its bowl along local +X.  With the pose
# convention used by the controller, positive pitch therefore lowers the tip.
SHAKE_MAX_DOWNWARD_INCLINE_DEGREES = 30.0
ROLL_MAX_AMPLITUDE_DEGREES = 15.0

# TruePowderWeighting-compatible weighing limits.  Only the weighing policy
# uses these limits; endpoint probe decoding continues to use the constants
# above so the perception input format is unchanged.
WEIGHING_SHAKE_MAX_DISTANCE_M = 0.025
WEIGHING_MAX_DOWNWARD_INCLINE_DEGREES = 30.0
WEIGHING_INCLINE_SPEED_FACTOR = 0.15


@dataclass(frozen=True)
class DecodedPowderAction:
    """Physical parameters for one Roll-then-Shake policy action."""

    shake_distance_m: float
    shake_speed_factor: float
    shake_incline_degrees: float
    roll_amplitude_degrees: float


# Endpoint probe protocol.  A probe is deliberately smaller than the
# weighing action: Roll is a preparation operation and is not selected by the
# perception policy.  Incline speed is fixed, while Shake speed is learned.
PROBE_MIN_SHAKE_DISTANCE_M = 0.002
PROBE_MAX_SHAKE_DISTANCE_M = 0.015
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
        if not np.isfinite(float(self.amplitude)):
            raise ValueError("probe amplitude must be finite")
        if float(self.amplitude) < 0.0:
            raise ValueError("probe amplitude must be non-negative")
        if not np.isfinite(float(self.speed_factor)) or float(self.speed_factor) <= 0.0:
            raise ValueError("probe speed_factor must be positive and finite")


def decode_probe_action(action: Sequence[float] | np.ndarray) -> ProbeAction:
    """Decode a normalized ``[kind, amplitude, speed]`` probe vector.

    ``kind`` is represented by a binary value (0 = Incline, 1 = Shake).
    Incline uses normalized amplitude in ``[0, 1]`` and fixed speed 0.15.
    Shake uses normalized amplitude and speed in ``[0, 1]``.
    """

    values = np.asarray(action, dtype=np.float64).reshape(-1)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("probe action must contain three finite values")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("probe action values must be in [0, 1]")
    kind = "shake" if values[0] >= 0.5 else "incline"
    if kind == "incline":
        amplitude = float(values[1] * PROBE_MAX_INCLINE_DEGREES)
        speed = PROBE_INCLINE_SPEED_FACTOR
    else:
        amplitude = float(
            PROBE_MIN_SHAKE_DISTANCE_M
            + values[1]
            * (PROBE_MAX_SHAKE_DISTANCE_M - PROBE_MIN_SHAKE_DISTANCE_M)
        )
        speed = float(
            PROBE_MIN_SHAKE_SPEED_FACTOR
            + values[2]
            * (PROBE_MAX_SHAKE_SPEED_FACTOR - PROBE_MIN_SHAKE_SPEED_FACTOR)
        )
    return ProbeAction(kind=kind, amplitude=amplitude, speed_factor=speed)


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
            * (WEIGHING_SHAKE_MAX_DISTANCE_M - SHAKE_MIN_DISTANCE_M)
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
            * WEIGHING_MAX_DOWNWARD_INCLINE_DEGREES
        ),
        roll_amplitude_degrees=float(
            roll_amplitude * ROLL_MAX_AMPLITUDE_DEGREES
        ),
    )
