"""Resolve the dimensionless adaptive AoR apparatus without Isaac imports."""

from __future__ import annotations

import math
from typing import Any


def resolve_apparatus(
    template: dict[str, Any],
    particle_diameter_m: float,
    *,
    size_preset: str | None = None,
    outlet_height_override_m: float | None = None,
) -> dict[str, Any]:
    """Return concrete SI dimensions for one monodisperse particle diameter."""

    diameter = float(particle_diameter_m)
    if not math.isfinite(diameter) or diameter <= 0.0:
        raise ValueError("particle_diameter_m must be positive and finite")
    if template.get("scaling_mode") != "particle_diameter":
        raise ValueError("adaptive apparatus requires scaling_mode=particle_diameter")
    included_angle = float(template["funnel_cone_included_angle_deg"])
    if not math.isclose(included_angle, 60.0, abs_tol=1.0e-12):
        raise ValueError("adaptive funnel included angle is fixed to 60 degrees")

    plate_top = float(template["measurement_plate_top_z_m"])
    plate_diameter = (
        float(template["measurement_plate_diameter_particle_diameters"]) * diameter
    )
    if outlet_height_override_m is not None:
        outlet_height = float(outlet_height_override_m)
    elif size_preset in template.get("funnel_outlet_height_m_by_size_preset", {}):
        outlet_height = float(
            template["funnel_outlet_height_m_by_size_preset"][size_preset]
        )
    else:
        outlet_height = (
            float(template["funnel_outlet_height_particle_diameters"]) * diameter
        )
    if not math.isfinite(outlet_height) or outlet_height <= 0.0:
        raise ValueError("funnel outlet height must be positive and finite")
    funnel_height = float(template["funnel_height_particle_diameters"]) * diameter
    outlet_diameter = (
        float(template["funnel_outlet_diameter_particle_diameters"]) * diameter
    )
    top_diameter = outlet_diameter + 2.0 * funnel_height * math.tan(
        math.radians(0.5 * included_angle)
    )
    resolved = {
        "scaling_mode": "particle_diameter",
        "particle_diameter_m": diameter,
        "plate_top_z_m": plate_top,
        "plate_radius_m": 0.5 * plate_diameter,
        "plate_diameter_m": plate_diameter,
        "plate_thickness_m": float(
            template["measurement_plate_thickness_particle_diameters"]
        )
        * diameter,
        "catch_plate_top_z_m": float(template["catch_plate_top_z_m"]),
        "catch_plate_half_extent_m": float(template["catch_plate_half_extent_m"]),
        "catch_plate_thickness_m": float(template["catch_plate_thickness_m"]),
        "funnel_bottom_z_m": plate_top + outlet_height,
        "funnel_height_m": funnel_height,
        "funnel_cone_included_angle_deg": included_angle,
        "funnel_outlet_diameter_m": outlet_diameter,
        "funnel_top_diameter_m": top_diameter,
        "funnel_wall_segments": int(template["funnel_wall_segments"]),
        "funnel_wall_thickness_m": float(
            template["funnel_wall_thickness_particle_diameters"]
        )
        * diameter,
        "gate_thickness_m": float(template["gate_thickness_particle_diameters"])
        * diameter,
        "gate_overlap_above_outlet_m": float(
            template["gate_overlap_above_outlet_particle_diameters"]
        )
        * diameter,
        "release_detection_distance_m": float(
            template["release_detection_distance_particle_diameters"]
        )
        * diameter,
    }
    if resolved["plate_radius_m"] >= resolved["catch_plate_half_extent_m"]:
        raise ValueError("measurement disk must fit above the lower catch plate")
    return resolved


def resolve_visualization(
    template: dict[str, Any], plate_diameter_m: float
) -> dict[str, list[float]]:
    diameter = float(plate_diameter_m)
    return {
        "camera_eye_m": [
            diameter * float(value)
            for value in template["camera_eye_plate_diameters"]
        ],
        "camera_target_m": [
            diameter * float(value)
            for value in template["camera_target_plate_diameters"]
        ],
    }
