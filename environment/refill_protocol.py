"""Seeded refill helpers that do not depend on an Isaac/PhysX session."""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def validate_refill_seeds(seeds: Sequence[int], count: int) -> list[int]:
    """Require one non-negative integer seed for each selected environment."""
    values = list(seeds)
    if len(values) != count:
        raise ValueError(f"expected {count} refill seeds, received {len(values)}")
    result = []
    for seed in values:
        if isinstance(seed, (bool, np.bool_)):
            raise ValueError("refill seeds must be non-negative integers")
        try:
            value = operator.index(seed)
        except TypeError as exc:
            raise ValueError("refill seeds must be non-negative integers") from exc
        if value < 0:
            raise ValueError("refill seeds must be non-negative integers")
        result.append(value)
    return result


def make_refill_state(
    parameters: dict[str, Any],
    env_origin: Sequence[float],
    seed: int,
    envelope_radius_scale: float,
    pose_generator: Callable[..., tuple[np.ndarray, np.ndarray, tuple[int, int, int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate world-frame XYZW poses and zero velocities for a fresh charge.

    The existing grain generator authors environment-local positions. PhysX
    tensor setters take world poses, so add the environment origin exactly once.
    Only placement/orientation changes: existing collider shapes and material
    parameters remain attached to the same grain bodies.
    """
    refill_seed = validate_refill_seeds([seed], 1)[0]
    count = int(parameters["particle_count"])
    origin = np.asarray(env_origin, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("env_origin must contain three finite coordinates")
    positions, orientations, _ = pose_generator(
        count=count,
        center_xy=tuple(parameters["center"][:2]),
        bottom_z=float(parameters["block_bottom_z"]),
        planform_size=tuple(parameters["size"][:2]),
        nominal_radius=float(parameters["particle_radius"]),
        envelope_radius_scale=float(envelope_radius_scale),
        spacing_scale=float(parameters["spacing_scale"]),
        seed=refill_seed,
        jitter_radius_fraction=float(parameters["initial_jitter_radius_fraction"]),
    )
    positions = np.asarray(positions, dtype=np.float64)
    orientations = np.asarray(orientations, dtype=np.float64)
    if positions.shape != (count, 3) or orientations.shape != (count, 4):
        raise ValueError("refill pose generator returned incompatible grain arrays")
    if not np.isfinite(positions).all() or not np.isfinite(orientations).all():
        raise ValueError("refill poses must be finite")
    poses = np.empty((count, 7), dtype=np.float64)
    poses[:, :3] = positions + origin
    poses[:, 3:] = orientations
    return poses, np.zeros((count, 6), dtype=np.float64)
