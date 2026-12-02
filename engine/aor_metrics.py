"""Pure NumPy metrics used by the independent angle-of-repose search."""

from __future__ import annotations

from typing import Any

import numpy as np


def finite_difference_motion_statistics(
    current_positions_xyz: np.ndarray,
    previous_positions_xyz: np.ndarray,
    *,
    selected_mask: np.ndarray,
    sample_duration_s: float,
    displacement_threshold_m: float,
    speed_percentile: float,
) -> dict[str, float | int]:
    """Summarize motion of identical particle indices at two sample times."""

    current = np.asarray(current_positions_xyz, dtype=np.float64)
    previous = np.asarray(previous_positions_xyz, dtype=np.float64)
    selected = np.asarray(selected_mask, dtype=bool).copy()
    if current.ndim != 2 or current.shape[1] != 3:
        raise ValueError("current_positions_xyz must have shape (N, 3)")
    if previous.shape != current.shape:
        raise ValueError("current and previous positions must have the same shape")
    if selected.shape != (current.shape[0],):
        raise ValueError("selected_mask must contain one bool per particle")
    if sample_duration_s <= 0.0 or displacement_threshold_m < 0.0:
        raise ValueError("sample duration must be positive and threshold non-negative")
    if not 0.0 < speed_percentile <= 1.0:
        raise ValueError("speed_percentile must be in (0, 1]")

    selected &= np.isfinite(current).all(axis=1)
    selected &= np.isfinite(previous).all(axis=1)
    if not selected.any():
        raise ValueError("No finite selected particles for motion statistics")

    displacement = np.linalg.norm(current[selected] - previous[selected], axis=1)
    speed = displacement / float(sample_duration_s)
    return {
        "sample_count": int(speed.size),
        "rms_speed_m_s": float(np.sqrt(np.mean(speed * speed))),
        "speed_percentile_m_s": float(np.quantile(speed, speed_percentile)),
        "mobile_fraction": float(np.mean(displacement > displacement_threshold_m)),
    }


def fit_angle_of_repose(
    positions_xyz: np.ndarray,
    *,
    plate_top_z_m: float,
    particle_radius_m: float,
    radial_bins: int = 28,
    surface_quantile: float = 0.99,
    base_radius_quantile: float = 0.99,
    fit_height_fraction: tuple[float, float] = (0.18, 0.82),
    min_particles_per_bin: int = 12,
) -> dict[str, Any]:
    """Fit the middle side slope of a settled radial pile.

    This intentionally matches the accepted AoR implementation used by the
    existing powder-property scripts: a robust radial center, a high surface
    quantile in each radial bin, and a weighted line fit over the middle
    height interval.
    """

    positions = np.asarray(positions_xyz, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions_xyz must have shape (N, 3)")
    if radial_bins < 8:
        raise ValueError("radial_bins must be at least 8")
    if not 0.5 <= surface_quantile < 1.0:
        raise ValueError("surface_quantile must be in [0.5, 1.0)")
    if not 0.5 <= base_radius_quantile < 1.0:
        raise ValueError("base_radius_quantile must be in [0.5, 1.0)")
    low_fraction, high_fraction = map(float, fit_height_fraction)
    if not 0.0 < low_fraction < high_fraction < 1.0:
        raise ValueError("fit_height_fraction must satisfy 0 < low < high < 1")

    finite = np.isfinite(positions).all(axis=1)
    positions = positions[finite]
    minimum_center_z = plate_top_z_m + 0.20 * particle_radius_m
    positions = positions[positions[:, 2] >= minimum_center_z]
    minimum_count = max(100, radial_bins * min_particles_per_bin)
    if positions.shape[0] < minimum_count:
        raise ValueError("Too few pile particles for a stable angle fit")

    relative_top_z = positions[:, 2] + particle_radius_m - plate_top_z_m
    apex_cut = float(np.quantile(relative_top_z, 0.80))
    top_mask = relative_top_z >= apex_cut
    if top_mask.sum() < 10:
        top_mask = relative_top_z >= np.quantile(relative_top_z, 0.65)
    center_xy = np.median(positions[top_mask, :2], axis=0)

    radial = np.linalg.norm(positions[:, :2] - center_xy, axis=1)
    radial_limit = float(np.quantile(radial, base_radius_quantile))
    if radial_limit <= 2.0 * particle_radius_m:
        raise ValueError("Pile radial extent is too small")

    edges = np.linspace(0.0, radial_limit, radial_bins + 1)
    bin_index = np.clip(np.digitize(radial, edges) - 1, 0, radial_bins - 1)
    surface_r: list[float] = []
    surface_z: list[float] = []
    bin_counts: list[int] = []
    for index in range(radial_bins):
        mask = bin_index == index
        count = int(mask.sum())
        if count < min_particles_per_bin:
            continue
        surface_r.append(float(np.median(radial[mask])))
        surface_z.append(float(np.quantile(relative_top_z[mask], surface_quantile)))
        bin_counts.append(count)

    if len(surface_r) < 6:
        raise ValueError("Too few populated radial bins for angle fitting")

    surface_r_array = np.asarray(surface_r)
    surface_z_array = np.asarray(surface_z)
    pile_height = float(np.quantile(surface_z_array, 0.98))
    fit_mask = (
        (surface_z_array >= low_fraction * pile_height)
        & (surface_z_array <= high_fraction * pile_height)
        & (surface_r_array >= 1.5 * particle_radius_m)
    )
    if fit_mask.sum() < 4:
        order = np.argsort(surface_r_array)
        middle = order[max(1, len(order) // 5) : max(5, 4 * len(order) // 5)]
        fit_mask = np.zeros_like(surface_r_array, dtype=bool)
        fit_mask[middle] = True

    fit_r = surface_r_array[fit_mask]
    fit_z = surface_z_array[fit_mask]
    weights = np.sqrt(np.asarray(bin_counts, dtype=np.float64)[fit_mask])
    slope, intercept = np.polyfit(fit_r, fit_z, deg=1, w=weights)
    predicted = slope * fit_r + intercept
    residual_sum = float(np.sum((fit_z - predicted) ** 2))
    total_sum = float(np.sum((fit_z - fit_z.mean()) ** 2))
    r_squared = 1.0 - residual_sum / max(total_sum, np.finfo(float).eps)
    angle_deg = float(np.degrees(np.arctan(max(0.0, -slope))))
    height_radius_angle_deg = float(np.degrees(np.arctan2(pile_height, radial_limit)))

    return {
        "angle_deg": angle_deg,
        "height_radius_angle_deg": height_radius_angle_deg,
        "slope": float(slope),
        "intercept_m": float(intercept),
        "r_squared": float(r_squared),
        "pile_height_m": pile_height,
        "base_radius_m": radial_limit,
        "base_radius_quantile": float(base_radius_quantile),
        "center_x_m": float(center_xy[0]),
        "center_y_m": float(center_xy[1]),
        "pile_particle_count": int(positions.shape[0]),
        "surface_bin_count": int(len(surface_r)),
        "fit_bin_count": int(fit_mask.sum()),
        "surface_profile": [
            {"radius_m": float(radius), "height_m": float(height)}
            for radius, height in zip(surface_r_array, surface_z_array)
        ],
    }
