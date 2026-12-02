"""Rigid-grain angle-of-repose experiment for Isaac Lab 3 / Isaac Sim 6.

Unlike the legacy search in this directory, this program never creates a PBD
particle system.  Every representative grain is an independent rotating rigid
body.  The current protocol supports separate 0.3, 0.6, and 1.0 mm runs and a
controlled mixture of spheres and volume-equivalent triangular trimers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from isaaclab.app import AppLauncher


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "rigid_aor_config.json"

parser = argparse.ArgumentParser(
    description="Run the discrete rigid-grain angle-of-repose rig.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
parser.add_argument("--profile", default="medium", help="profile name in the JSON config")
parser.add_argument(
    "--size-preset",
    choices=("d0p3mm", "d0p6mm", "d1p0mm"),
    default=None,
    help="one monodisperse diameter/count condition",
)
parser.add_argument("--particle-count", type=int, default=None)
parser.add_argument("--spacing-scale", type=float, default=None)
parser.add_argument(
    "--physics-frequency-hz",
    type=int,
    choices=(1000, 2000),
    default=None,
    help="explicit physics-rate override; the search protocol defaults to 1000 Hz",
)
parser.add_argument(
    "--shape",
    choices=("sphere", "triangle_trimer", "sphere_trimer_mix", "dumbbell"),
    default=None,
)
parser.add_argument("--trimer-fraction", type=float, default=None)
parser.add_argument(
    "--funnel-outlet-height-mm",
    type=float,
    default=None,
    help="single-run absolute outlet height above the measurement disk",
)
parser.add_argument("--static-friction", type=float, default=None)
parser.add_argument("--apparatus-static-friction", type=float, default=None,
                    help="effective particle-apparatus static friction; enables independent contact pairs")
parser.add_argument("--measurement-plate-static-friction", type=float, default=None,
                    help="override only the measurement disk pair friction; requires apparatus friction")
parser.add_argument("--save-final-particles", type=Path, default=None,
                    help="save final poses and shape labels for offline morphology diagnostics")
parser.add_argument("--dynamic-static-ratio", type=float, default=None)
parser.add_argument("--linear-damping", type=float, default=None)
parser.add_argument("--angular-damping", type=float, default=None)
parser.add_argument("--cohesion-bond-number", type=float, default=None)
parser.add_argument("--rolling-resistance-coefficient", type=float, default=None)
parser.add_argument("--rolling-inertia-mode", choices=("runtime_tensor", "legacy_sphere"),
                    default="legacy_sphere", help="original nominal-sphere limiter by default; runtime_tensor is opt-in")
parser.add_argument("--lobe-radius-scale", type=float, default=None)
parser.add_argument("--lobe-center-separation-scale", type=float, default=None)
parser.add_argument("--seed", type=int, default=20260830)
parser.add_argument("--output", type=Path, default=None, help="result JSON path")
parser.add_argument(
    "--batch-plan",
    type=Path,
    default=None,
    help="JSONL search plan; runs all pending candidates in one Isaac process",
)
parser.add_argument("--batch-output-dir", type=Path, default=None)
parser.add_argument(
    "--batch-shard-count",
    type=int,
    default=1,
    help="number of deterministic batch-plan shards",
)
parser.add_argument(
    "--batch-shard-index",
    type=int,
    default=0,
    help="zero-based shard handled by this process",
)
parser.add_argument("--max-candidates", type=int, default=None)
parser.add_argument("--max-hours", type=float, default=None)
parser.add_argument(
    "--replay-results",
    type=Path,
    default=None,
    help="raw_results.jsonl (or its directory) containing a candidate to replay",
)
parser.add_argument("--replay-candidate-key", default=None)
parser.add_argument("--save-usd", type=Path, default=None, help="optional final USD snapshot")
parser.add_argument(
    "--hold-seconds",
    type=float,
    default=0.0,
    help="visible final-pile hold; zero keeps the window open until it is closed",
)
parser.add_argument("--render-every", type=int, default=2)
parser.add_argument(
    "--max-post-release-seconds",
    type=float,
    default=None,
    help="override post-release observation time for smoke tests",
)
parser.add_argument(
    "--minimum-released-fraction",
    type=float,
    default=None,
    help="override the measurement release-fraction quality threshold",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.particle_count is not None and args_cli.particle_count < 100:
    parser.error("--particle-count must be at least 100")
if args_cli.render_every < 1:
    parser.error("--render-every must be positive")
if args_cli.hold_seconds < 0.0:
    parser.error("--hold-seconds cannot be negative")
if (
    args_cli.funnel_outlet_height_mm is not None
    and args_cli.funnel_outlet_height_mm <= 0.0
):
    parser.error("--funnel-outlet-height-mm must be positive")
if args_cli.batch_plan is not None and args_cli.batch_output_dir is None:
    parser.error("--batch-output-dir is required with --batch-plan")
if args_cli.batch_plan is None and args_cli.batch_output_dir is not None:
    parser.error("--batch-plan is required with --batch-output-dir")
if args_cli.batch_shard_count < 1:
    parser.error("--batch-shard-count must be positive")
if not 0 <= args_cli.batch_shard_index < args_cli.batch_shard_count:
    parser.error("--batch-shard-index must be in [0, batch-shard-count)")
if args_cli.batch_plan is None and (
    args_cli.batch_shard_count != 1 or args_cli.batch_shard_index != 0
):
    parser.error("batch sharding requires --batch-plan")
if args_cli.max_candidates is not None and args_cli.max_candidates < 1:
    parser.error("--max-candidates must be positive")
if args_cli.max_hours is not None and args_cli.max_hours <= 0.0:
    parser.error("--max-hours must be positive")
if args_cli.minimum_released_fraction is not None and not 0.0 <= args_cli.minimum_released_fraction <= 1.0:
    parser.error("--minimum-released-fraction must be in [0, 1]")
if (args_cli.replay_results is None) != (args_cli.replay_candidate_key is None):
    parser.error("--replay-results and --replay-candidate-key must be used together")
if args_cli.batch_plan is not None and args_cli.replay_results is not None:
    parser.error("batch execution and single-candidate replay are mutually exclusive")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb.settings  # noqa: E402
import omni.kit.app  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

sys.path.insert(0, str(SCRIPT_DIR))
from RigidPowderParticles import (  # noqa: E402
    create_rigid_powder,
    make_funnel_grain_poses,
    nominal_sphere_mass_kg,
)
from adaptive_apparatus import resolve_apparatus, resolve_visualization  # noqa: E402
from aor_metrics import fit_angle_of_repose  # noqa: E402
from rolling_inertia import MODEL as INERTIA_MODEL, principal_inertias, rolling_torques  # noqa: E402
from contact_friction import (  # noqa: E402
    WALL_PARAMETER, PAIR_PROTOCOL, resolve_contact_friction, bind_contact_friction,
)
from dynamic_aor_metrics import (  # noqa: E402
    largest_supported_component,
    largest_supported_component_indices,
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.expanduser().resolve().open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("configuration root must be an object")
    return value


def _effective_parameters(config: dict[str, Any]) -> dict[str, Any]:
    profiles = config.get("profiles")
    if not isinstance(profiles, dict) or args_cli.profile not in profiles:
        raise KeyError(
            f"unknown profile {args_cli.profile!r}; available={sorted((profiles or {}).keys())}"
        )
    particle = dict(config["particle"])
    particle.update(dict(profiles[args_cli.profile]))
    size_preset = args_cli.size_preset or str(particle["size_preset"])
    presets = config.get("particle_size_presets", {})
    if size_preset not in presets:
        raise KeyError(
            f"unknown size preset {size_preset!r}; available={sorted(presets)}"
        )
    size = dict(presets[size_preset])
    for key in (
        "density_kg_m3",
        "shape",
        "trimer_fraction",
        "lobe_radius_scale",
        "lobe_center_separation_scale",
        "spacing_scale",
        "initial_jitter_radius_fraction",
        "initialize_triangle_trimers_horizontal",
        "color",
        "restitution",
    ):
        if key in size:
            particle[key] = size[key]
    particle["size_preset"] = size_preset
    particle["nominal_radius_m"] = 0.5 * float(size["nominal_diameter_m"])
    particle["particle_count"] = int(size["particle_count"])
    overrides = {
        "particle_count": args_cli.particle_count,
        "spacing_scale": args_cli.spacing_scale,
        "shape": args_cli.shape,
        "trimer_fraction": args_cli.trimer_fraction,
        "static_friction": args_cli.static_friction,
        "apparatus_static_friction": args_cli.apparatus_static_friction,
        "measurement_plate_static_friction": args_cli.measurement_plate_static_friction,
        "dynamic_static_ratio": args_cli.dynamic_static_ratio,
        "linear_damping": args_cli.linear_damping,
        "angular_damping": args_cli.angular_damping,
        "cohesion_bond_number": args_cli.cohesion_bond_number,
        "rolling_resistance_coefficient": args_cli.rolling_resistance_coefficient,
        "lobe_radius_scale": args_cli.lobe_radius_scale,
        "lobe_center_separation_scale": args_cli.lobe_center_separation_scale,
    }
    particle.update({key: value for key, value in overrides.items() if value is not None})
    # Restitution is a fixed protocol choice. Dynamic friction is always a
    # derived parameter, so a search cannot accidentally vary it independently.
    particle["restitution"] = 0.0
    particle["dynamic_friction"] = (
        float(particle["static_friction"])
        * float(particle["dynamic_static_ratio"])
    )
    if getattr(args_cli, "_legacy_friction", False):
        particle.pop(WALL_PARAMETER, None)
    contact = resolve_contact_friction(particle)
    if contact["model"] == PAIR_PROTOCOL:
        particle["apparatus_dynamic_friction"] = contact["particle_apparatus"]["dynamic_friction"]
    return particle


def _effective_config(
    config: dict[str, Any], parameters: dict[str, Any]
) -> dict[str, Any]:
    """Resolve all particle-diameter-scaled apparatus dimensions in SI units."""

    effective = dict(config)
    effective["simulation"] = dict(config["simulation"])
    mass_scale_by_size = effective["simulation"].get(
        "numerical_particle_mass_scale_by_size_preset"
    )
    if isinstance(mass_scale_by_size, dict):
        selected_mass_scale = mass_scale_by_size.get(str(parameters["size_preset"]))
        if selected_mass_scale is None:
            raise KeyError(
                "missing numerical mass scale for size preset "
                f"{parameters['size_preset']!r}"
            )
        effective["simulation"]["numerical_particle_mass_scale"] = float(
            selected_mass_scale
        )
    if args_cli.physics_frequency_hz is not None:
        effective["simulation"]["dt_s"] = 1.0 / float(args_cli.physics_frequency_hz)
    effective["measurement"] = dict(config["measurement"])
    if args_cli.minimum_released_fraction is not None:
        effective["measurement"]["minimum_released_fraction"] = float(
            args_cli.minimum_released_fraction
        )
    diameter = 2.0 * float(parameters["nominal_radius_m"])
    apparatus_template = dict(config["apparatus"])
    apparatus = resolve_apparatus(
        apparatus_template,
        diameter,
        size_preset=str(parameters["size_preset"]),
        outlet_height_override_m=(
            None
            if args_cli.funnel_outlet_height_mm is None
            else 0.001 * float(args_cli.funnel_outlet_height_mm)
        ),
    )
    effective["apparatus"] = apparatus
    effective["visualization"] = resolve_visualization(
        dict(config["visualization"]), float(apparatus["plate_diameter_m"])
    )
    return effective


def _validate(config: dict[str, Any], parameters: dict[str, Any]) -> None:
    for section in ("simulation", "apparatus", "measurement", "particle"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"missing configuration section: {section}")
    radius = float(parameters["nominal_radius_m"])
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("nominal_radius_m must be positive and finite")
    if int(parameters["particle_count"]) < 100:
        raise ValueError("particle_count must be at least 100")
    if float(parameters["dynamic_friction"]) > float(parameters["static_friction"]):
        raise ValueError("dynamic_friction cannot exceed static_friction")
    ratio = float(parameters["dynamic_static_ratio"])
    if not 0.0 < ratio <= 1.0:
        raise ValueError("dynamic_static_ratio must be in (0, 1]")
    if float(parameters["restitution"]) != 0.0:
        raise ValueError("the current protocol fixes restitution to zero")
    for name in ("cohesion_bond_number", "rolling_resistance_coefficient"):
        if not math.isfinite(float(parameters[name])) or float(parameters[name]) < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    shape = str(parameters["shape"])
    if shape == "dumbbell":
        envelope_scale = float(parameters["lobe_radius_scale"]) + 0.5 * float(
            parameters["lobe_center_separation_scale"]
        )
    elif shape in {"triangle_trimer", "sphere_trimer_mix"}:
        envelope_scale = (1.0 + 2.0 / math.sqrt(3.0)) / math.pow(3.0, 1.0 / 3.0)
    else:
        envelope_scale = 1.0
    required_spacing = 2.0 * (
        envelope_scale + float(parameters["initial_jitter_radius_fraction"])
    )
    if float(parameters["spacing_scale"]) <= required_spacing:
        raise ValueError(
            "spacing_scale is too small for the selected shape envelope and jitter"
        )
    trimer_fraction = float(parameters["trimer_fraction"])
    if not 0.0 <= trimer_fraction <= 1.0:
        raise ValueError("trimer_fraction must be in [0, 1]")
    apparatus = config["apparatus"]
    diameter = 2.0 * radius
    outlet = float(apparatus["funnel_outlet_diameter_m"])
    if outlet / diameter < 8.0 - 1.0e-9:
        raise ValueError("rigid representative grains require funnel D/d >= 8")
    if float(apparatus["funnel_bottom_z_m"]) <= float(apparatus["plate_top_z_m"]):
        raise ValueError("funnel outlet must be above the plate")
    if float(apparatus["plate_radius_m"]) <= radius:
        raise ValueError("measurement plate radius must exceed one grain radius")
    if not math.isclose(
        float(apparatus["funnel_cone_included_angle_deg"]),
        60.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError("funnel included angle is fixed to 60 degrees")
    if float(apparatus.get("gate_overlap_above_outlet_m", 0.0)) < 0.0:
        raise ValueError("gate overlap cannot be negative")
    simulation = config["simulation"]
    if float(simulation["dt_s"]) <= 0.0:
        raise ValueError("simulation.dt_s must be positive")
    if float(
        simulation["maximum_depenetration_distance_per_step_diameters"]
    ) <= 0.0:
        raise ValueError(
            "maximum depenetration distance per step must be positive"
        )
    if float(simulation["numerical_particle_mass_scale"]) <= 0.0:
        raise ValueError("numerical particle mass scale must be positive")
    allowed_dt = (0.001, 0.0005)
    if not any(
        math.isclose(float(simulation["dt_s"]), value, abs_tol=1.0e-12)
        for value in allowed_dt
    ):
        raise ValueError("physics frequency must be either 1000 or 2000 Hz")
    update_steps = max(
        1,
        round(float(simulation["dem_force_update_interval_s"]) / float(simulation["dt_s"])),
    )
    simulation["dem_force_update_steps"] = update_steps
    if not math.isclose(
        update_steps * float(simulation["dt_s"]),
        float(simulation["dem_force_update_interval_s"]),
        abs_tol=1.0e-12,
    ):
        raise ValueError("DEM force update interval must be an integer number of steps")
    if not math.isclose(float(simulation["pre_release_hold_s"]), 1.0, abs_tol=1e-12):
        raise ValueError("gate opening time is fixed to 1.0 s")
    gravity_ramp_s = float(simulation["pre_release_gravity_ramp_s"])
    if not 0.0 <= gravity_ramp_s < float(simulation["pre_release_hold_s"]):
        raise ValueError("pre-release gravity ramp must fit inside the hold time")
    if not math.isclose(float(simulation["settle_check_interval_s"]), 0.2, abs_tol=1e-12):
        raise ValueError("stationary checks are fixed to 0.2 s intervals")
    if int(simulation["settle_required_checks"]) != 3:
        raise ValueError("exactly three consecutive stationary checks are required")
    minimum_measurement_s = float(
        simulation["minimum_measurement_time_after_gate_s"]
    )
    if not math.isclose(minimum_measurement_s, 2.0, abs_tol=1e-12):
        raise ValueError("minimum measurement time is fixed to 2.0 s")
    if not math.isclose(float(simulation["post_release_maximum_s"]), 15.0, abs_tol=1e-12):
        raise ValueError("post-gate duration is fixed to at most 15.0 s")
    if minimum_measurement_s >= float(simulation["post_release_maximum_s"]):
        raise ValueError("minimum measurement time must be below the post-gate limit")


def _box(
    stage,
    path: str,
    *,
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    contact_offset: float,
    rotation_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    rotation_degrees: float = 0.0,
) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if abs(rotation_degrees) > 1.0e-12:
        axis = Gf.Vec3f(*map(float, rotation_axis)).GetNormalized()
        angle = 0.5 * math.radians(rotation_degrees)
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(
            Gf.Quatf(float(math.cos(angle)), axis * float(math.sin(angle)))
        )
    xform.AddScaleOp(UsdGeom.XformOp.PrecisionFloat).Set(
        Gf.Vec3f(*map(float, half_extents))
    )
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    physx_collision.CreateRestOffsetAttr().Set(0.0)
    physx_collision.CreateContactOffsetAttr().Set(float(contact_offset))
    return cube


def _cylinder(
    stage,
    path: str,
    *,
    center: tuple[float, float, float],
    radius: float,
    height: float,
    contact_offset: float,
) -> UsdGeom.Cylinder:
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateAxisAttr("Z")
    cylinder.CreateRadiusAttr(float(radius))
    cylinder.CreateHeightAttr(float(height))
    UsdGeom.Xformable(cylinder.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(*map(float, center))
    )
    UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim()).CreateCollisionEnabledAttr().Set(
        True
    )
    physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(cylinder.GetPrim())
    physx_collision.CreateRestOffsetAttr().Set(0.0)
    physx_collision.CreateContactOffsetAttr().Set(float(contact_offset))
    return cylinder


def _create_funnel(stage, cfg: dict[str, Any]) -> UsdPhysics.CollisionAPI:
    root_path = "/World/AoR/Funnel"
    UsdGeom.Xform.Define(stage, root_path)
    bottom_z = float(cfg["funnel_bottom_z_m"])
    height = float(cfg["funnel_height_m"])
    included_angle = float(cfg["funnel_cone_included_angle_deg"])
    outlet_radius = 0.5 * float(cfg["funnel_outlet_diameter_m"])
    segments = int(cfg["funnel_wall_segments"])
    thickness = float(cfg["funnel_wall_thickness_m"])
    gate_thickness = float(cfg["gate_thickness_m"])
    gate_overlap = float(cfg.get("gate_overlap_above_outlet_m", 0.0))
    # PhysX defaults target centimetre-scale scenes.  Scale the contact shell
    # with the grain diameter so sub-millimetre walls do not repel particles
    # from an unrealistically large distance.
    contact_offset = 0.05 * float(cfg["particle_diameter_m"])
    half_angle = math.radians(0.5 * included_angle)
    radial_growth = height * math.tan(half_angle)
    top_radius = outlet_radius + radial_growth
    slant = math.hypot(height, radial_growth)
    wall_center_radius = (
        0.5 * (top_radius + outlet_radius) + 0.5 * thickness * math.cos(half_angle)
    )
    center_z = bottom_z + 0.5 * height - 0.5 * thickness * math.sin(half_angle)
    tangent_half = (top_radius + thickness) * math.tan(math.pi / segments) * 1.05
    camera_azimuth = -0.25 * math.pi
    camera_facing = set(
        sorted(
            range(segments),
            key=lambda index: abs(
                math.atan2(
                    math.sin(2.0 * math.pi * index / segments - camera_azimuth),
                    math.cos(2.0 * math.pi * index / segments - camera_azimuth),
                )
            ),
        )[: segments // 2]
    )
    for index in range(segments):
        azimuth = 2.0 * math.pi * index / segments
        frame_path = f"{root_path}/SegmentFrame_{index:02d}"
        frame = UsdGeom.Xform.Define(stage, frame_path)
        UsdGeom.Xformable(frame.GetPrim()).AddRotateZOp(
            UsdGeom.XformOp.PrecisionFloat
        ).Set(float(math.degrees(azimuth)))
        wall = _box(
            stage,
            f"{frame_path}/Wall",
            center=(wall_center_radius, 0.0, center_z),
            half_extents=(0.5 * thickness, tangent_half, 0.5 * slant),
            contact_offset=contact_offset,
            rotation_axis=(0.0, 1.0, 0.0),
            rotation_degrees=0.5 * included_angle,
        )
        if index in camera_facing:
            UsdGeom.Imageable(wall.GetPrim()).MakeInvisible()
    gate = _box(
        stage,
        f"{root_path}/Gate",
        center=(0.0, 0.0, bottom_z + 0.5 * (gate_overlap - gate_thickness)),
        half_extents=(
            outlet_radius + 3.0 * thickness,
            outlet_radius + 3.0 * thickness,
            0.5 * (gate_thickness + gate_overlap),
        ),
        contact_offset=contact_offset,
    )
    return UsdPhysics.CollisionAPI(gate.GetPrim())


def _configure_physics(stage, simulation: dict[str, Any]) -> None:
    scene = UsdPhysics.Scene.Get(stage, "/World/physicsScene")
    if not scene:
        scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
    api = PhysxSchema.PhysxSceneAPI.Get(stage, "/World/physicsScene")
    if not api:
        api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    api.CreateEnableGPUDynamicsAttr().Set(True)
    api.CreateBroadphaseTypeAttr().Set("GPU")
    api.CreateSolverTypeAttr().Set("TGS")
    api.CreateMinPositionIterationCountAttr().Set(int(simulation["position_iterations"]))
    api.CreateMinVelocityIterationCountAttr().Set(int(simulation["velocity_iterations"]))
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)


def _make_simulation(config: dict[str, Any]) -> tuple[SimulationContext, Any]:
    device = args_cli.device or "cuda:0"
    if not str(device).lower().startswith("cuda"):
        raise ValueError("the rigid-grain experiment requires a CUDA device")
    stage = sim_utils.create_new_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    simulation = config["simulation"]
    sim = SimulationContext(
        SimulationCfg(
            dt=float(simulation["dt_s"]),
            render_interval=int(args_cli.render_every),
            device=device,
            # Keep Fabric enabled for both search and replay.  The rigid-body
            # tensor view and GPU dynamics depend on this path.  The headful
            # replay launcher disables only RTX Hydra's Fabric transform read
            # setting, which avoids the viewport warning without disrupting
            # physics updates.
            use_fabric=True,
            physics=PhysxCfg(),
            physics_prim_path="/World/physicsScene",
        )
    )
    _configure_physics(sim.stage, simulation)
    if not args_cli.headless:
        light_cfg = sim_utils.DomeLightCfg(intensity=2800.0, color=(0.78, 0.78, 0.78))
        light_cfg.func("/World/VisualizationDomeLight", light_cfg)
    return sim, sim.stage


class _RigidDemContactModel:
    """Coulomb rolling torque plus short-range, momentum-balanced cohesion.

    PhysX rigid contacts do not expose DEM rolling friction or surface energy.
    These two explicit terms supply those missing rigid-DEM effects without
    converting the grains to PBD particles.
    """

    def __init__(self, cloud, parameters: dict[str, Any], simulation: dict[str, Any]):
        self.cloud = cloud
        self.bond_number = float(parameters["cohesion_bond_number"])
        self.rolling = float(parameters["rolling_resistance_coefficient"])
        self.radius = float(parameters["nominal_radius_m"])
        self.mass = float(cloud.grain_mass_kg)
        self.update_steps = int(simulation["dem_force_update_steps"])
        self.update_interval_s = self.update_steps * float(simulation["dt_s"])
        self.cohesion_range = (
            float(simulation["cohesion_cutoff_diameters"]) - 1.0
        ) * 2.0 * self.radius
        if self.cohesion_range < 0.0:
            raise ValueError("cohesion_cutoff_diameters must be at least one")
        self.cutoff = 2.0 * float(np.max(cloud.envelope_radii_m)) + self.cohesion_range
        self.maximum_contacts = float(simulation["cohesion_maximum_equivalent_contacts"])
        self._force_tensor = None
        self._torque_tensor = None
        self._updates = 0
        self.inertia_mode = args_cli.rolling_inertia_mode
        self.runtime_masses, self.inertias_body = cloud.runtime_mass_properties()
        self.inertia_moments, self.inertia_axes = principal_inertias(self.inertias_body)
        if not np.allclose(self.runtime_masses, self.mass, rtol=1e-5, atol=0):
            raise RuntimeError("runtime mass differs from authored scaled mass")
        self._limited_body_updates = 0
        self.mass_property_summary = {}
        for label in np.unique(cloud.shape_labels):
            selected = cloud.shape_labels == label
            normalized = self.inertia_moments[selected] / (self.runtime_masses[selected, None] * self.radius**2)
            self.mass_property_summary[str(label)] = {
                "count": int(np.count_nonzero(selected)),
                "mass_kg_min": float(self.runtime_masses[selected].min()),
                "mass_kg_max": float(self.runtime_masses[selected].max()),
                "principal_inertia_over_mr2_min": normalized.min(axis=0).tolist(),
                "principal_inertia_over_mr2_max": normalized.max(axis=0).tolist(),
            }
        print(f"[INERTIA] mode={self.inertia_mode} {json.dumps(self.mass_property_summary)}", flush=True)

    @property
    def enabled(self) -> bool:
        return self.bond_number > 0.0 or self.rolling > 0.0

    def _update(self) -> None:
        poses = self.cloud.poses()
        positions = poses[:, :3]
        velocities = self.cloud.velocities()
        forces = np.zeros((self.cloud.count, 3), dtype=np.float64)
        torques = np.zeros_like(forces)
        weight = self.mass * 9.81

        contacting = np.zeros(self.cloud.count, dtype=bool)
        if self.bond_number > 0.0 or self.rolling > 0.0:
            from scipy.spatial import cKDTree

            pairs = cKDTree(positions).query_pairs(self.cutoff, output_type="ndarray")
            if pairs.size:
                first = pairs[:, 0]
                second = pairs[:, 1]
                delta = positions[second] - positions[first]
                distance = np.linalg.norm(delta, axis=1)
                valid = distance > 1.0e-12
                first = first[valid]
                second = second[valid]
                delta = delta[valid]
                distance = distance[valid]
                contact_distance = (
                    self.cloud.envelope_radii_m[first]
                    + self.cloud.envelope_radii_m[second]
                )
                contact_like = distance <= contact_distance + 0.1 * self.radius
                contacting[first[contact_like]] = True
                contacting[second[contact_like]] = True
                if self.bond_number > 0.0:
                    cohesive = distance <= contact_distance + self.cohesion_range
                    first_c = first[cohesive]
                    second_c = second[cohesive]
                    delta_c = delta[cohesive]
                    distance_c = distance[cohesive]
                    contact_c = contact_distance[cohesive]
                    taper = np.ones_like(distance_c)
                    outside = distance_c > contact_c
                    taper[outside] = np.maximum(
                        0.0,
                        (contact_c[outside] + self.cohesion_range - distance_c[outside])
                        / max(self.cohesion_range, 1.0e-12),
                    )
                    pair_force = (
                        delta_c
                        / distance_c[:, None]
                        * (self.bond_number * weight * taper)[:, None]
                    )
                    np.add.at(forces, first_c, pair_force)
                    np.add.at(forces, second_c, -pair_force)
                    force_norm = np.linalg.norm(forces, axis=1)
                    maximum = self.maximum_contacts * self.bond_number * weight
                    clip = force_norm > maximum
                    forces[clip] *= (maximum / force_norm[clip])[:, None]

        if self.rolling > 0.0:
            angular_velocity = velocities[:, 3:6]
            angular_speed = np.linalg.norm(angular_velocity, axis=1)
            # Rolling resistance is a contact effect, not an airborne angular
            # brake. The conservative bounding-sphere neighbor test also
            # covers contacts involving randomly oriented trimers.
            rotating = (angular_speed > 1.0e-5) & contacting
            maximum_torque = self.rolling * weight * self.radius
            # A fixed Coulomb torque would cross zero between DEM updates and
            # create artificial angular chatter. Cap it by the torque needed
            # to stop (not reverse) a nominal sphere over one update interval.
            nominal_inertia = 0.4 * self.mass * self.radius**2
            stopping_torque = (
                nominal_inertia * angular_speed / self.update_interval_s
            )
            torque_magnitude = np.minimum(maximum_torque, stopping_torque)
            torques[rotating] = (
                -angular_velocity[rotating]
                / angular_speed[rotating, None]
                * torque_magnitude[rotating, None]
            )
            if self.inertia_mode == "runtime_tensor":
                torques, limited = rolling_torques(
                    angular_velocity, poses[:, 3:7], self.inertia_moments,
                    self.inertia_axes, maximum_torque, self.update_interval_s, contacting,
                )
                self._limited_body_updates += int(np.count_nonzero(limited))

        self._force_tensor, self._torque_tensor = self.cloud.make_wrench_tensors(
            forces, torques
        )
        self._updates += 1

    def before_step(self, absolute_step: int) -> None:
        if not self.enabled:
            return
        if self._force_tensor is None or absolute_step % self.update_steps == 0:
            self._update()
        self.cloud.apply_wrench_tensors(self._force_tensor, self._torque_tensor)

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "rolling_inertia_mode": self.inertia_mode,
            "rolling_inertia_model": INERTIA_MODEL if self.inertia_mode == "runtime_tensor" else "legacy-nominal-sphere",
            "runtime_mass_properties": self.mass_property_summary,
            "stopping_cap_body_updates": self._limited_body_updates,
            "cohesion_bond_number": self.bond_number,
            "rolling_resistance_coefficient": self.rolling,
            "maximum_neighbor_query_distance_m": self.cutoff,
            "cohesion_range_beyond_contact_m": self.cohesion_range,
            "rolling_is_contact_gated": True,
            "force_update_steps": self.update_steps,
            "force_update_interval_s": self.update_interval_s,
            "force_update_count": self._updates,
        }


_absolute_step = 0


def _step(sim: SimulationContext, count: int, contact_model=None) -> None:
    global _absolute_step
    for index in range(int(count)):
        if not simulation_app.is_running():
            raise KeyboardInterrupt("Isaac Sim window was closed")
        if contact_model is not None:
            contact_model.before_step(_absolute_step)
        sim.step(render=(not args_cli.headless and index % int(args_cli.render_every) == 0))
        _absolute_step += 1


def _pre_release_settle(
    sim: SimulationContext,
    simulation: dict[str, Any],
    contact_model=None,
) -> None:
    """Gently compact the initially authored charge, then hold at full gravity."""

    dt = float(simulation["dt_s"])
    total_steps = math.ceil(float(simulation["pre_release_hold_s"]) / dt)
    ramp_steps = round(float(simulation["pre_release_gravity_ramp_s"]) / dt)
    gravity_attr = UsdPhysics.Scene.Get(
        sim.stage, "/World/physicsScene"
    ).GetGravityMagnitudeAttr()
    for index in range(total_steps):
        if ramp_steps > 0 and index < ramp_steps:
            gravity_attr.Set(9.81 * float(index + 1) / float(ramp_steps))
        elif index == ramp_steps:
            gravity_attr.Set(9.81)
        _step(sim, 1, contact_model)
    gravity_attr.Set(9.81)


def _subset_diagnostics(
    positions: np.ndarray,
    mask: np.ndarray,
    shape_labels: np.ndarray,
) -> dict[str, Any]:
    subset = positions[mask]
    if not subset.size:
        return {
            "count": 0,
            "shape_counts": {},
            "radial_quantiles_m": None,
            "z_quantiles_m": None,
        }
    radial = np.hypot(subset[:, 0], subset[:, 1])
    labels, label_counts = np.unique(shape_labels[mask], return_counts=True)
    return {
        "count": int(subset.shape[0]),
        "shape_counts": {
            str(label): int(label_count)
            for label, label_count in zip(labels, label_counts)
        },
        "radial_quantiles_m": {
            "minimum": float(np.min(radial)),
            "median": float(np.median(radial)),
            "maximum": float(np.max(radial)),
        },
        "z_quantiles_m": {
            "minimum": float(np.min(subset[:, 2])),
            "median": float(np.median(subset[:, 2])),
            "maximum": float(np.max(subset[:, 2])),
        },
    }


def _run_until_measurement(
    sim: SimulationContext,
    cloud,
    simulation: dict[str, Any],
    apparatus: dict[str, Any],
    measurement: dict[str, Any],
    detection_plane: float,
    contact_model=None,
) -> dict[str, Any]:
    """Advance after gate opening until three stationary checks or the configured limit."""

    dt = float(simulation["dt_s"])
    interval_steps = round(float(simulation["settle_check_interval_s"]) / dt)
    maximum_seconds = (
        float(args_cli.max_post_release_seconds)
        if args_cli.max_post_release_seconds is not None
        else float(simulation["post_release_maximum_s"])
    )
    maximum_steps = round(maximum_seconds / dt)
    stable_required = int(simulation["settle_required_checks"])
    minimum_measurement_steps = round(
        float(simulation["minimum_measurement_time_after_gate_s"]) / dt
    )
    stable = 0
    elapsed_steps = 0
    last_check: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    radius = float(cloud.nominal_radius)
    plate_top = float(apparatus["plate_top_z_m"])
    plate_radius = float(apparatus["plate_radius_m"])
    catch_plate_top = float(apparatus["catch_plate_top_z_m"])
    catch_plate_frozen = np.zeros(cloud.count, dtype=bool)
    stationary_threshold = (
        float(simulation["stationary_effective_speed_diameters_per_s"])
        * 2.0
        * radius
    )
    depenetration_speed_limit = (
        float(simulation["maximum_depenetration_distance_per_step_diameters"])
        * 2.0
        * radius
        / dt
    )
    required_fraction = float(simulation["stationary_required_fraction"])
    previous_poses: np.ndarray | None = None
    maximum_observed_pile_motion_speed = 0.0
    while elapsed_steps < maximum_steps:
        chunk = min(interval_steps, maximum_steps - elapsed_steps)
        _step(sim, chunk, contact_model)
        elapsed_steps += chunk
        current_poses = cloud.poses()
        positions = current_poses[:, :3]
        finite = np.isfinite(current_poses).all(axis=1)
        reached_catch_plate = finite & (
            positions[:, 2] <= catch_plate_top + cloud.envelope_radii_m
        )
        newly_frozen = reached_catch_plate & ~catch_plate_frozen
        if np.any(reached_catch_plate):
            cloud.zero_velocities(reached_catch_plate)
            catch_plate_frozen |= reached_catch_plate
        candidate_mask = (
            finite
            & (positions[:, 2] < detection_plane)
            & (positions[:, 2] >= plate_top - 0.35 * radius)
            & (np.hypot(positions[:, 0], positions[:, 1]) <= plate_radius - radius)
        )
        candidate_indices = np.flatnonzero(candidate_mask)
        pile_indices = np.empty(0, dtype=np.int64)
        connectivity_error = None
        if candidate_indices.size:
            try:
                local_indices, _ = largest_supported_component_indices(
                    positions[candidate_indices],
                    particle_diameter_m=2.0 * radius,
                    link_distance_particle_diameters=float(
                        measurement["connectivity_link_diameters"]
                    ),
                    plate_top_z_m=plate_top,
                    plate_support_tolerance_particle_diameters=float(
                        measurement["plate_support_tolerance_diameters"]
                    ),
                )
                pile_indices = candidate_indices[local_indices]
            except ValueError as exc:
                connectivity_error = str(exc)

        stationary_fraction = 0.0
        maximum_effective_speed = None
        effective_speed_quantiles = None
        linear_speed_quantiles = None
        angular_surface_speed_quantiles = None
        maximum_observed_pile_motion_speed_this_check = None
        maximum_observed_pile_motion_to_depenetration_limit_ratio = None
        if pile_indices.size and previous_poses is not None:
            sample_duration = chunk * dt
            linear_speed = np.linalg.norm(
                current_poses[pile_indices, :3] - previous_poses[pile_indices, :3],
                axis=1,
            ) / sample_duration
            current_q = current_poses[pile_indices, 3:7]
            previous_q = previous_poses[pile_indices, 3:7]
            current_q /= np.maximum(np.linalg.norm(current_q, axis=1, keepdims=True), 1.0e-12)
            previous_q /= np.maximum(np.linalg.norm(previous_q, axis=1, keepdims=True), 1.0e-12)
            quaternion_dot = np.clip(
                np.abs(np.sum(current_q * previous_q, axis=1)), 0.0, 1.0
            )
            angular_speed = 2.0 * np.arccos(quaternion_dot) / sample_duration
            angular_surface_speed = radius * angular_speed
            effective_speed = np.sqrt(linear_speed**2 + angular_surface_speed**2)
            stationary_fraction = float(np.mean(effective_speed <= stationary_threshold))
            maximum_effective_speed = float(np.max(effective_speed))
            maximum_observed_pile_motion_speed_this_check = maximum_effective_speed
            maximum_observed_pile_motion_speed = max(
                maximum_observed_pile_motion_speed,
                maximum_observed_pile_motion_speed_this_check,
            )
            maximum_observed_pile_motion_to_depenetration_limit_ratio = (
                maximum_observed_pile_motion_speed_this_check
                / depenetration_speed_limit
            )
            linear_speed_quantiles = {
                "p50_m_s": float(np.quantile(linear_speed, 0.50)),
                "p90_m_s": float(np.quantile(linear_speed, 0.90)),
                "p99_m_s": float(np.quantile(linear_speed, 0.99)),
            }
            angular_surface_speed_quantiles = {
                "p50_m_s": float(np.quantile(angular_surface_speed, 0.50)),
                "p90_m_s": float(np.quantile(angular_surface_speed, 0.90)),
                "p99_m_s": float(np.quantile(angular_surface_speed, 0.99)),
            }
            effective_speed_quantiles = {
                "p50_m_s": float(np.quantile(effective_speed, 0.50)),
                "p90_m_s": float(np.quantile(effective_speed, 0.90)),
                "p99_m_s": float(np.quantile(effective_speed, 0.99)),
            }
        passed = (
            previous_poses is not None
            and effective_speed_quantiles is not None
            and elapsed_steps >= minimum_measurement_steps
            and pile_indices.size
            >= int(measurement["minimum_main_component_particles"])
            and stationary_fraction >= required_fraction
        )
        stable = stable + 1 if passed else 0
        last_check = {
            "time_after_gate_s": elapsed_steps * dt,
            "pile_particle_count": int(pile_indices.size),
            "stationary_fraction": stationary_fraction,
            "stationary_effective_speed_threshold_m_s": stationary_threshold,
            "stationary_effective_speed_threshold_diameters_per_s": float(
                simulation["stationary_effective_speed_diameters_per_s"]
            ),
            "stationary_classification": "pose_change_over_check_interval",
            "maximum_effective_speed_m_s": maximum_effective_speed,
            "depenetration_speed_limit_m_s": depenetration_speed_limit,
            "maximum_observed_pile_motion_speed_m_s": (
                maximum_observed_pile_motion_speed_this_check
            ),
            "maximum_observed_pile_motion_to_depenetration_limit_ratio": (
                maximum_observed_pile_motion_to_depenetration_limit_ratio
            ),
            "effective_speed_quantiles": effective_speed_quantiles,
            "linear_speed_quantiles": linear_speed_quantiles,
            "angular_surface_speed_quantiles": angular_surface_speed_quantiles,
            "passed": bool(passed),
            "consecutive_stationary_checks": stable,
            "connectivity_error": connectivity_error,
            "catch_plate_frozen_count": int(np.count_nonzero(catch_plate_frozen)),
            "catch_plate_newly_frozen_count": int(np.count_nonzero(newly_frozen)),
        }
        history.append(last_check)
        previous_poses = current_poses
        print(
            f"[SETTLE] t={elapsed_steps * dt:.1f}s pile={pile_indices.size} "
            f"stationary={100.0 * stationary_fraction:.1f}% "
            f"v90={1000.0 * (effective_speed_quantiles or {}).get('p90_m_s', 0.0):.3f}mm/s "
            f"linear90={1000.0 * (linear_speed_quantiles or {}).get('p90_m_s', 0.0):.3f}mm/s "
            f"rotation90={1000.0 * (angular_surface_speed_quantiles or {}).get('p90_m_s', 0.0):.3f}mm/s "
            f"consecutive={stable}/{stable_required}",
            flush=True,
        )
        if stable >= stable_required:
            break
    settled = stable >= stable_required
    timeout_reason = (
        f"timeout_{maximum_seconds:g}s"
        if args_cli.max_post_release_seconds is None
        else "timeout_override"
    )
    return {
        "settled": settled,
        "measurement_time_after_gate_s": elapsed_steps * dt,
        "measurement_reason": "early_settled" if settled else timeout_reason,
        "stationary_fraction": (
            float(last_check["stationary_fraction"]) if last_check else 0.0
        ),
        "consecutive_stationary_checks": stable,
        "depenetration_speed_limit_m_s": depenetration_speed_limit,
        "maximum_observed_pile_motion_speed_m_s": maximum_observed_pile_motion_speed,
        "maximum_observed_pile_motion_to_depenetration_limit_ratio": (
            maximum_observed_pile_motion_speed / depenetration_speed_limit
        ),
        "catch_plate_frozen_count": int(np.count_nonzero(catch_plate_frozen)),
        "last_check": last_check,
        "check_history": history,
    }


def _empty_fit(count: int, measurement: dict[str, Any]) -> dict[str, Any]:
    return {
        "angle_deg": 0.0,
        "height_radius_angle_deg": 0.0,
        "slope": 0.0,
        "intercept_m": 0.0,
        "r_squared": -1.0,
        "pile_height_m": 0.0,
        "base_radius_m": 0.0,
        "pile_particle_count": int(count),
        "surface_bin_count": 0,
        "fit_bin_count": 0,
        "surface_profile": [],
        "base_radius_quantile": float(measurement["base_radius_quantile"]),
    }


def _measure(
    positions: np.ndarray,
    *,
    radius: float,
    apparatus: dict[str, Any],
    measurement: dict[str, Any],
    initial_count: int,
    detection_plane: float,
) -> dict[str, Any]:
    plate_top = float(apparatus["plate_top_z_m"])
    plate_radius = float(apparatus["plate_radius_m"])
    finite = np.isfinite(positions).all(axis=1)
    released = finite & (positions[:, 2] < detection_plane)
    plate_mask = (
        released
        & (positions[:, 2] >= plate_top - 0.35 * radius)
        & (np.hypot(positions[:, 0], positions[:, 1]) <= plate_radius - radius)
    )
    candidates = positions[plate_mask]
    connectivity_error = None
    connectivity: dict[str, Any] = {"main_component_particle_count": 0, "main_component_fraction": 0.0}
    pile = np.empty((0, 3), dtype=np.float64)
    try:
        pile, connectivity = largest_supported_component(
            candidates,
            particle_diameter_m=2.0 * radius,
            link_distance_particle_diameters=float(measurement["connectivity_link_diameters"]),
            plate_top_z_m=plate_top,
            plate_support_tolerance_particle_diameters=float(
                measurement["plate_support_tolerance_diameters"]
            ),
        )
    except ValueError as exc:
        connectivity_error = str(exc)
    fit = _empty_fit(pile.shape[0], measurement)
    fit_error = None
    if connectivity_error is None:
        try:
            fit = fit_angle_of_repose(
                pile,
                plate_top_z_m=plate_top,
                particle_radius_m=radius,
                radial_bins=int(measurement["radial_bins"]),
                surface_quantile=float(measurement["surface_quantile"]),
                base_radius_quantile=float(measurement["base_radius_quantile"]),
                fit_height_fraction=tuple(
                    map(float, measurement["fit_height_fraction"])
                ),
                min_particles_per_bin=int(measurement["minimum_particles_per_bin"]),
            )
        except ValueError as exc:
            fit_error = str(exc)
    released_count = int(np.count_nonzero(released))
    retained_fraction = float(candidates.shape[0] / max(released_count, 1))
    edge_bins = int(measurement["edge_azimuth_bins"])
    edge_inner_radius = (
        float(measurement["edge_annulus_inner_radius_fraction"]) * plate_radius
    )
    edge_particle_count = 0
    edge_coverage_fraction = 0.0
    if pile.shape[0]:
        pile_radius = np.hypot(pile[:, 0], pile[:, 1])
        edge = pile[pile_radius >= edge_inner_radius]
        edge_particle_count = int(edge.shape[0])
        if edge_particle_count:
            azimuth = np.mod(np.arctan2(edge[:, 1], edge[:, 0]), 2.0 * math.pi)
            occupied = np.unique(
                np.minimum(
                    (azimuth * edge_bins / (2.0 * math.pi)).astype(np.int64),
                    edge_bins - 1,
                )
            )
            edge_coverage_fraction = float(occupied.size / edge_bins)
    checks = {
        "all_positions_finite": bool(np.all(finite)),
        "released_enough": released_count / initial_count >= float(measurement["minimum_released_fraction"]),
        "connected_pile": connectivity_error is None,
        "main_component_large": int(connectivity.get("main_component_particle_count", 0))
        >= int(measurement["minimum_main_component_particles"]),
        "fit_succeeded": fit_error is None and connectivity_error is None,
        "negative_slope": float(fit["slope"]) < 0.0,
        "fit_r_squared": float(fit["r_squared"]) >= float(measurement["minimum_fit_r_squared"]),
        "pile_reaches_plate_edge": edge_coverage_fraction
        >= float(measurement["minimum_edge_coverage_fraction"]),
        "pile_clear_of_funnel": (
            float(apparatus["funnel_bottom_z_m"])
            - float(apparatus["plate_top_z_m"])
            - float(fit["pile_height_m"])
        )
        >= float(measurement["minimum_outlet_clearance_diameters"])
        * (2.0 * radius),
    }
    return {
        **fit,
        "initial_particle_count": int(initial_count),
        "released_particle_count": released_count,
        "released_fraction": released_count / initial_count,
        "plate_candidate_particle_count": int(candidates.shape[0]),
        "deposited_particle_count": int(pile.shape[0]),
        "plate_retained_fraction": retained_fraction,
        "edge_particle_count": edge_particle_count,
        "edge_coverage_fraction": edge_coverage_fraction,
        "edge_azimuth_bins": edge_bins,
        "edge_annulus_inner_radius_m": edge_inner_radius,
        "outlet_clearance_m": (
            float(apparatus["funnel_bottom_z_m"])
            - float(apparatus["plate_top_z_m"])
            - float(fit["pile_height_m"])
        ),
        "connectivity": connectivity,
        "connectivity_error": connectivity_error,
        "fit_error": fit_error,
        "quality_checks": checks,
        "quality_ok": all(checks.values()),
        "quality_fail_reasons": [name for name, passed in checks.items() if not passed],
    }


def _hold_final(sim: SimulationContext, label: str) -> None:
    if args_cli.headless:
        return
    seconds = float(args_cli.hold_seconds)
    print(f"[VIEW] {label}", flush=True)
    if seconds == 0.0:
        print("[VIEW] Close the Isaac Sim window to finish.", flush=True)
        while simulation_app.is_running():
            simulation_app.update()
    else:
        deadline = time.monotonic() + seconds
        while simulation_app.is_running() and time.monotonic() < deadline:
            simulation_app.update()


def run(config: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
    global _absolute_step
    _absolute_step = 0
    simulation = config["simulation"]
    apparatus = config["apparatus"]
    measurement = config["measurement"]
    radius = float(parameters["nominal_radius_m"])
    sim: SimulationContext | None = None
    start = time.monotonic()
    try:
        sim, stage = _make_simulation(config)
        plate_top = float(apparatus["plate_top_z_m"])
        plate_radius = float(apparatus["plate_radius_m"])
        plate_thickness = float(apparatus["plate_thickness_m"])
        apparatus_contact_offset = 0.1 * radius
        _cylinder(
            stage,
            "/World/AoR/MeasurementPlate",
            center=(0.0, 0.0, plate_top - 0.5 * plate_thickness),
            radius=plate_radius,
            height=plate_thickness,
            contact_offset=apparatus_contact_offset,
        )
        catch_top = float(apparatus["catch_plate_top_z_m"])
        catch_half = float(apparatus["catch_plate_half_extent_m"])
        catch_thickness = float(apparatus["catch_plate_thickness_m"])
        _box(
            stage,
            "/World/AoR/CatchPlate",
            center=(0.0, 0.0, catch_top - 0.5 * catch_thickness),
            half_extents=(catch_half, catch_half, 0.5 * catch_thickness),
            contact_offset=apparatus_contact_offset,
        )
        gate = _create_funnel(stage, apparatus)

        count = int(parameters["particle_count"])
        shape = str(parameters["shape"])
        has_trimers = shape == "triangle_trimer" or (
            shape == "sphere_trimer_mix" and float(parameters["trimer_fraction"]) > 0.0
        )
        if has_trimers:
            envelope_scale = (1.0 + 2.0 / math.sqrt(3.0)) / math.pow(3.0, 1.0 / 3.0)
        elif shape == "dumbbell":
            envelope_scale = float(parameters["lobe_radius_scale"]) + 0.5 * float(
                parameters["lobe_center_separation_scale"]
            )
        else:
            envelope_scale = 1.0
        positions, orientations, grid_shape = make_funnel_grain_poses(
            count=count,
            funnel_bottom_z=float(apparatus["funnel_bottom_z_m"]),
            funnel_height=float(apparatus["funnel_height_m"]),
            outlet_radius=0.5 * float(apparatus["funnel_outlet_diameter_m"]),
            cone_half_angle_degrees=0.5
            * float(apparatus["funnel_cone_included_angle_deg"]),
            nominal_radius=radius,
            envelope_radius_scale=envelope_scale,
            spacing_scale=float(parameters["spacing_scale"]),
            seed=int(args_cli.seed),
            jitter_radius_fraction=float(parameters["initial_jitter_radius_fraction"]),
            support_top_z=(
                float(apparatus["funnel_bottom_z_m"])
                + float(apparatus["gate_overlap_above_outlet_m"])
            ),
        )
        cloud = create_rigid_powder(
            stage,
            positions=positions,
            orientations_xyzw=orientations,
            nominal_radius=radius,
            density=float(parameters["density_kg_m3"]),
            static_friction=float(parameters["static_friction"]),
            dynamic_friction=float(parameters["dynamic_friction"]),
            restitution=float(parameters["restitution"]),
            linear_damping=float(parameters["linear_damping"]),
            angular_damping=float(parameters["angular_damping"]),
            maximum_depenetration_velocity=(
                float(
                    simulation[
                        "maximum_depenetration_distance_per_step_diameters"
                    ]
                )
                * (2.0 * radius)
                / float(simulation["dt_s"])
            ),
            numerical_mass_scale=float(simulation["numerical_particle_mass_scale"]),
            initialize_triangle_trimers_horizontal=bool(
                parameters["initialize_triangle_trimers_horizontal"]
            ),
            shape=shape,
            trimer_fraction=float(parameters["trimer_fraction"]),
            shape_seed=int(args_cli.seed) + 1_000_003,
            lobe_radius_scale=float(parameters["lobe_radius_scale"]),
            lobe_center_separation_scale=float(parameters["lobe_center_separation_scale"]),
            color=tuple(map(float, parameters["color"])),
            grid_shape=grid_shape,
        )
        contact_friction = bind_contact_friction(stage, cloud.root_path, parameters)
        if contact_friction["model"] == PAIR_PROTOCOL:
            expected_colliders = int(apparatus["funnel_wall_segments"]) + 3
            if len(contact_friction["apparatus_collider_paths"]) != expected_colliders:
                raise RuntimeError("not all funnel, gate and plate colliders were bound")
        print(f"[CONTACT-FRICTION] {json.dumps(contact_friction)}", flush=True)
        omni.kit.app.get_app().update()
        sim.reset()
        cloud.initialize_physics_view()
        contact_model = _RigidDemContactModel(cloud, parameters, simulation)
        if not args_cli.headless:
            sim.set_camera_view(
                eye=tuple(map(float, config["visualization"]["camera_eye_m"])),
                target=tuple(map(float, config["visualization"]["camera_target_m"])),
            )
            sim.render()

        dt = float(simulation["dt_s"])
        _pre_release_settle(sim, simulation, contact_model)
        detection_plane = float(apparatus["funnel_bottom_z_m"]) - float(
            apparatus["release_detection_distance_m"]
        )
        pre_positions = cloud.positions()
        pre_radial = np.hypot(pre_positions[:, 0], pre_positions[:, 1])
        pre_below_detection_mask = pre_positions[:, 2] < detection_plane
        # A genuine closed-gate leak remains under or near the measurement
        # disk. Rare bodies expelled over the hopper rim must be reported as
        # escaped initialization outliers rather than mislabeled gate leaks.
        leak_capture_radius = float(apparatus["plate_radius_m"]) + radius
        pre_leaked_mask = pre_below_detection_mask & (
            pre_radial <= leak_capture_radius
        )
        pre_escaped_mask = pre_below_detection_mask & ~pre_leaked_mask
        pre_leaked_fraction = float(np.mean(pre_leaked_mask))
        pre_escaped_fraction = float(np.mean(pre_escaped_mask))
        pre_below_detection_fraction = float(np.mean(pre_below_detection_mask))
        pre_release_leak_diagnostics = _subset_diagnostics(
            pre_positions, pre_leaked_mask, cloud.shape_labels
        )
        pre_release_escape_diagnostics = _subset_diagnostics(
            pre_positions, pre_escaped_mask, cloud.shape_labels
        )
        gate.GetCollisionEnabledAttr().Set(False)
        UsdGeom.Imageable(gate.GetPrim()).MakeInvisible()
        omni.kit.app.get_app().update()

        settle = _run_until_measurement(
            sim,
            cloud,
            simulation,
            apparatus,
            measurement,
            detection_plane,
            contact_model=contact_model,
        )
        final_positions = cloud.positions()
        if args_cli.save_final_particles is not None:
            snapshot = args_cli.save_final_particles.expanduser().resolve()
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(snapshot, poses=cloud.poses(), shape_labels=cloud.shape_labels)
        angle = _measure(
            final_positions,
            radius=radius,
            apparatus=apparatus,
            measurement=measurement,
            initial_count=count,
            detection_plane=detection_plane,
        )
        angle["quality_checks"]["pre_release_not_leaking"] = (
            pre_leaked_fraction <= float(measurement["maximum_pre_release_leaked_fraction"])
        )
        angle["quality_checks"]["pre_release_not_escaping"] = (
            pre_escaped_fraction
            <= float(measurement["maximum_pre_release_escaped_fraction"])
        )
        angle["quality_checks"]["settled"] = bool(settle["settled"])
        angle["quality_ok"] = bool(all(angle["quality_checks"].values()))
        angle["quality_fail_reasons"] = [
            key for key, passed in angle["quality_checks"].items() if not passed
        ]
        angle["minimum_released_fraction"] = float(
            measurement["minimum_released_fraction"]
        )
        result = {
            "inertia_audit_protocol": INERTIA_MODEL if args_cli.rolling_inertia_mode == "runtime_tensor" else "legacy-nominal-sphere",
            "protocol_version": (
                "adaptive-true-powder-aor-rigid-v3-" + PAIR_PROTOCOL
                if contact_friction["model"] == PAIR_PROTOCOL
                else "adaptive-true-powder-aor-rigid-v2"
            ),
            "contact_friction": contact_friction,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "solver": "physx_discrete_rigid_bodies",
            "uses_pbd": False,
            "profile": args_cli.profile,
            "seed": int(args_cli.seed),
            "runtime_seconds": time.monotonic() - start,
            "parameters": parameters,
            "grid_shape": list(grid_shape),
            "shape_counts": cloud.shape_counts,
            "nominal_mass_per_grain_kg": cloud.physical_grain_mass_kg,
            "total_nominal_mass_kg": count * cloud.physical_grain_mass_kg,
            "simulation_mass_per_grain_kg": cloud.grain_mass_kg,
            "numerical_particle_mass_scale": cloud.numerical_mass_scale,
            "collision_volume_to_nominal_sphere_ratio": cloud.collision_volume_ratio,
            "pre_release_leaked_fraction": pre_leaked_fraction,
            "pre_release_leak_diagnostics": pre_release_leak_diagnostics,
            "pre_release_escaped_fraction": pre_escaped_fraction,
            "pre_release_escape_diagnostics": pre_release_escape_diagnostics,
            "pre_release_below_detection_fraction": pre_below_detection_fraction,
            "settle": settle,
            "measurement_time_after_gate_s": settle["measurement_time_after_gate_s"],
            "measurement_reason": settle["measurement_reason"],
            "settled": settle["settled"],
            "stationary_fraction": settle["stationary_fraction"],
            "consecutive_stationary_checks": settle[
                "consecutive_stationary_checks"
            ],
            "rigid_dem_contact_model": contact_model.summary(),
            "angle_of_repose": angle,
            "apparatus": apparatus,
            "simulation": simulation,
        }
        print(
            f"[RESULT] solver=rigid shape={parameters['shape']} count={count} "
            f"AoR={angle['angle_deg']:.3f}deg R2={angle['r_squared']:.4f} "
            f"released={100.0 * angle['released_fraction']:.2f}% "
            f"settled={settle['settled']} "
            f"quality={'PASS' if angle['quality_ok'] else 'FAIL'} "
            f"fails={','.join(angle['quality_fail_reasons']) or '-'}",
            flush=True,
        )
        if args_cli.save_usd is not None:
            usd_path = args_cli.save_usd.expanduser().resolve()
            usd_path.parent.mkdir(parents=True, exist_ok=True)
            stage.GetRootLayer().Export(str(usd_path))
            print(f"[USD] {usd_path}", flush=True)
        _hold_final(
            sim,
            f"Rigid grains | profile={args_cli.profile} | "
            f"AoR={angle['angle_deg']:.2f} deg | R2={angle['r_squared']:.3f}",
        )
        return result
    finally:
        if sim is not None:
            try:
                sim.stop()
            finally:
                SimulationContext.clear_instance()
                omni.kit.app.get_app().update()


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_batch_plan(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.expanduser().resolve().open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("candidate_key"), str):
                raise ValueError(f"invalid batch-plan row {line_number}")
            rows.append(row)
    if not rows:
        raise ValueError("batch plan contains no candidates")
    if len({row["candidate_key"] for row in rows}) != len(rows):
        raise ValueError("batch plan contains duplicate candidate keys")
    return rows


def _load_replay_record(path: Path, candidate_key: str) -> dict[str, Any]:
    source = path.expanduser().resolve()
    if source.is_dir():
        source = source / "raw_results.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"replay results do not exist: {source}")
    match = None
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
            if record.get("candidate_key") == candidate_key:
                match = record
    if match is None:
        raise KeyError(f"candidate {candidate_key!r} was not found in {source}")
    if match.get("status") != "ok" or not isinstance(match.get("parameters"), dict):
        raise ValueError("replay candidate is not a successful result record")
    return match


def _apply_replay_record(record: dict[str, Any]) -> None:
    parameters = record["parameters"]
    args_cli.apparatus_static_friction = parameters.get(WALL_PARAMETER)
    args_cli.measurement_plate_static_friction = parameters.get("measurement_plate_static_friction")
    args_cli._legacy_friction = WALL_PARAMETER not in parameters
    args_cli.profile = str(record.get("profile", "medium"))
    args_cli.size_preset = str(parameters["size_preset"])
    args_cli.particle_count = int(parameters["particle_count"])
    args_cli.shape = str(parameters["shape"])
    args_cli.trimer_fraction = float(parameters["trimer_fraction"])
    args_cli.static_friction = float(parameters["static_friction"])
    args_cli.dynamic_static_ratio = float(parameters["dynamic_static_ratio"])
    args_cli.linear_damping = float(parameters["linear_damping"])
    args_cli.angular_damping = float(parameters["angular_damping"])
    args_cli.cohesion_bond_number = float(parameters["cohesion_bond_number"])
    args_cli.rolling_resistance_coefficient = float(
        parameters["rolling_resistance_coefficient"]
    )
    args_cli.seed = int(record["seed"])


def _run_batch(config: dict[str, Any]) -> dict[str, Any]:
    complete_plan = _load_batch_plan(args_cli.batch_plan)
    shard_count = int(args_cli.batch_shard_count)
    shard_index = int(args_cli.batch_shard_index)
    plan = [
        row
        for global_index, row in enumerate(complete_plan)
        if global_index % shard_count == shard_index
    ]
    if not plan:
        raise ValueError(
            f"batch shard {shard_index}/{shard_count} contains no candidates"
        )
    output_dir = args_cli.batch_output_dir.expanduser().resolve()
    result_dir = output_dir / "candidates"
    raw_path = output_dir / "raw_results.jsonl"
    result_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_dir / "effective_config.json", config)
    all_pending = [
        row for row in plan if not (result_dir / f"{row['candidate_key']}.json").exists()
    ]
    completed_before = len(plan) - len(all_pending)
    pending = all_pending
    if args_cli.max_candidates is not None:
        pending = pending[: int(args_cli.max_candidates)]
    deadline = (
        time.monotonic() + float(args_cli.max_hours) * 3600.0
        if args_cli.max_hours is not None
        else math.inf
    )
    print(
        f"[BATCH] global_total={len(complete_plan)} shard={shard_index}/{shard_count} "
        f"shard_total={len(plan)} completed={completed_before} "
        f"pending_this_run={len(pending)} output={output_dir}",
        flush=True,
    )
    completed_this_run = 0
    errors_this_run = 0
    stop_reason = "plan_complete"
    parameter_names = (
        "cohesion_bond_number",
        "rolling_resistance_coefficient",
        "static_friction",
        "dynamic_static_ratio",
        "angular_damping",
        "linear_damping",
    )
    for row in pending:
        if time.monotonic() >= deadline:
            stop_reason = "wall_clock_budget_reached"
            break
        args_cli.profile = str(row.get("profile", "medium"))
        args_cli.size_preset = str(row["size_preset"])
        args_cli.particle_count = (
            None if row.get("particle_count") is None else int(row["particle_count"])
        )
        args_cli.spacing_scale = (
            None if row.get("spacing_scale") is None else float(row["spacing_scale"])
        )
        args_cli.funnel_outlet_height_mm = (
            None
            if row.get("funnel_outlet_height_mm") is None
            else float(row["funnel_outlet_height_mm"])
        )
        args_cli.shape = "sphere_trimer_mix"
        args_cli.trimer_fraction = float(row["trimer_fraction"])
        args_cli.seed = int(row["seed"])
        for name in parameter_names:
            setattr(args_cli, name, float(row["parameters"][name]))
        args_cli.apparatus_static_friction = row["parameters"].get(WALL_PARAMETER)
        args_cli._legacy_friction = WALL_PARAMETER not in row["parameters"]
        key = str(row["candidate_key"])
        print(
            f"[BATCH-RUN] key={key} size={args_cli.size_preset} "
            f"trimers={100.0 * args_cli.trimer_fraction:.0f}% seed={args_cli.seed}",
            flush=True,
        )
        started = time.monotonic()
        try:
            parameters = _effective_parameters(config)
            effective_config = _effective_config(config, parameters)
            _validate(effective_config, parameters)
            result = run(effective_config, parameters)
            expected_shapes = row.get("expected_shape_counts", {})
            if expected_shapes and (
                int(result["shape_counts"]["sphere"]) != int(expected_shapes["sphere"])
                or int(result["shape_counts"]["triangle_trimer"])
                != int(expected_shapes["triangle_trimer"])
            ):
                raise RuntimeError("authored shape counts do not match the search plan")
            result["candidate_key"] = key
            result["search_plan_row"] = row
            record = {"status": "ok", **result}
            _write_json_atomic(result_dir / f"{key}.json", record)
            (result_dir / f"{key}.error.json").unlink(missing_ok=True)
            completed_this_run += 1
        except Exception as exc:
            record = {
                "status": "error",
                "candidate_key": key,
                "search_plan_row": row,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "runtime_seconds": time.monotonic() - started,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            _write_json_atomic(result_dir / f"{key}.error.json", record)
            errors_this_run += 1
            print(f"[BATCH-ERROR] key={key} {record['error']}", file=sys.stderr, flush=True)
        _append_jsonl(raw_path, record)
        _write_json_atomic(
            output_dir / "progress.json",
            {
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "global_plan_total": len(complete_plan),
                "plan_total": len(plan),
                "shard_count": shard_count,
                "shard_index": shard_index,
                "successful_total": len(list(result_dir.glob("*.json")))
                - len(list(result_dir.glob("*.error.json"))),
                "completed_this_run": completed_this_run,
                "errors_this_run": errors_this_run,
            },
        )
    if len(all_pending) > len(pending):
        stop_reason = "candidate_cap_reached"
    summary = {
        "stop_reason": stop_reason,
        "global_plan_total": len(complete_plan),
        "plan_total": len(plan),
        "shard_count": shard_count,
        "shard_index": shard_index,
        "completed_this_run": completed_this_run,
        "errors_this_run": errors_this_run,
        "output_dir": str(output_dir),
    }
    print(f"[BATCH-DONE] {summary}", flush=True)
    return summary


def main() -> dict[str, Any]:
    config = _load_json(args_cli.config)
    if args_cli.batch_plan is not None:
        return _run_batch(config)
    replay_record = None
    if args_cli.replay_results is not None:
        replay_record = _load_replay_record(
            args_cli.replay_results, str(args_cli.replay_candidate_key)
        )
        _apply_replay_record(replay_record)
        original_angle = replay_record["angle_of_repose"]
        print(
            f"[REPLAY] key={replay_record['candidate_key']} "
            f"original_AoR={float(original_angle['angle_deg']):.3f}deg "
            f"original_settled={replay_record['settled']} "
            f"original_stationary={100.0 * float(replay_record['stationary_fraction']):.1f}%",
            flush=True,
        )
    parameters = _effective_parameters(config)
    effective_config = _effective_config(config, parameters)
    _validate(effective_config, parameters)
    apparatus = effective_config["apparatus"]
    print(
        "[CONFIG] "
        f"profile={args_cli.profile} size={parameters['size_preset']} "
        f"frequency={1.0 / float(effective_config['simulation']['dt_s']):.0f}Hz "
        f"radius={1000.0 * float(parameters['nominal_radius_m']):.3f}mm "
        f"diameter={1000.0 * 2.0 * float(parameters['nominal_radius_m']):.3f}mm "
        f"count={int(parameters['particle_count'])} shape={parameters['shape']} "
        f"trimer_fraction={float(parameters['trimer_fraction']):.2f} "
        f"plate_diameter={1000.0 * float(apparatus['plate_diameter_m']):.3f}mm "
        f"outlet_diameter={1000.0 * float(apparatus['funnel_outlet_diameter_m']):.3f}mm "
        f"outlet_height={1000.0 * float(apparatus['funnel_bottom_z_m'] - apparatus['plate_top_z_m']):.3f}mm "
        f"mu_s={float(parameters['static_friction']):.4g} "
        f"mu_d={float(parameters['dynamic_friction']):.4g} "
        f"total_mass={1000.0 * int(parameters['particle_count']) * nominal_sphere_mass_kg(float(parameters['nominal_radius_m']), float(parameters['density_kg_m3'])):.3f}g",
        flush=True,
    )
    result = run(effective_config, parameters)
    output = args_cli.output
    if output is None:
        if replay_record is not None:
            output = (
                SCRIPT_DIR
                / "outputs"
                / "rigid"
                / f"replay_{replay_record['candidate_key']}.json"
            )
        else:
            fraction_tag = f"t{int(round(100.0 * float(parameters['trimer_fraction']))):02d}"
            output = (
                SCRIPT_DIR
                / "outputs"
                / "rigid"
                / f"{parameters['size_preset']}_{fraction_tag}_{args_cli.profile}_seed_{args_cli.seed}.json"
            )
    output = output.expanduser().resolve()
    _write_json_atomic(output, result)
    print(f"[OUTPUT] {output}", flush=True)
    return result


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
