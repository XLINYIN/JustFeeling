"""Coulomb rolling torque with a runtime-inertia angular-impulse limit.

Inertia tensors are about the COM in the rigid-body-prim frame (PhysX tensors
110). Orientations are body-to-world XYZW. No mass or damping is modified.
"""
from __future__ import annotations

import numpy as np

MODEL = "runtime-inertia-principal-impulse-v1"


def rotation_matrices(quaternions_xyzw):
    q = np.asarray(quaternions_xyzw, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("invalid body quaternion")
    x, y, z, w = (q / norms).T
    return np.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), axis=-1).reshape(-1, 3, 3)


def principal_inertias(inertias_body):
    inertia = np.asarray(inertias_body, dtype=np.float64)
    if not np.all(np.isfinite(inertia)):
        raise ValueError("nonfinite runtime inertia")
    if not np.allclose(inertia, inertia.swapaxes(-1, -2), rtol=1e-5, atol=0):
        raise ValueError("runtime inertia must be symmetric")
    moments, axes = np.linalg.eigh(0.5*(inertia + inertia.swapaxes(-1, -2)))
    if np.any(moments <= 0):
        raise ValueError("runtime inertia must be positive definite")
    return moments, axes


def rolling_torques(omega_world, orientations_xyzw, moments, axes_body,
                    torque_limit, interval_s, contacting):
    """Limit each principal-axis impulse to its available angular momentum.

Away from stopping this is exactly -torque_limit * unit(omega). Near stopping,
    components are clipped independently. For an isolated body with frozen
    orientation this prevents any principal angular component reversing during
    one DEM interval. Contacts/gyro and orientation changes can also alter omega;
    this is an impulse limiter, not a guarantee on the full contact dynamics.
    """
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    omega = np.asarray(omega_world, dtype=np.float64)
    speed = np.linalg.norm(omega, axis=1)
    active = np.asarray(contacting, dtype=bool) & (speed > 1e-5)
    # Columns are the principal axes expressed in world coordinates.
    world_axes = rotation_matrices(orientations_xyzw) @ axes_body
    omega_principal = np.einsum("nji,nj->ni", world_axes, omega)
    limit = np.broadcast_to(np.asarray(torque_limit, dtype=np.float64), speed.shape)
    if np.any(limit < 0) or not np.all(np.isfinite(limit)):
        raise ValueError("invalid torque limit")
    raw = -omega_principal * (limit / np.maximum(speed, 1e-300))[:, None]
    stop = moments * np.abs(omega_principal) / interval_s
    capped = np.clip(raw, -stop, stop)
    torques = np.einsum("nij,nj->ni", world_axes, capped)
    torques[~active] = 0.0
    limited = active & np.any(np.abs(raw) > stop * (1+1e-10), axis=1)
    return torques, limited
