"""Discrete rigid-body representative grains for the angle-of-repose rig.

This module deliberately does not use PhysX PBD particles.  Every numerical
grain owns one independent rigid body.  The current search mixes true spheres
with volume-equivalent triangular three-sphere clumps.  The older overlapping
two-sphere clump remains available only for reproducing earlier checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp
from omni.physx.scripts import physicsUtils
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

from isaaclab_physx.physics import PhysxManager


def _finite_positive(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _finite_nonnegative(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return result


def nominal_sphere_mass_kg(radius_m: float, density_kg_m3: float) -> float:
    """Mass assigned to every representative grain, including clumps."""

    radius = _finite_positive(radius_m, "radius_m")
    density = _finite_positive(density_kg_m3, "density_kg_m3")
    return (4.0 / 3.0) * math.pi * radius**3 * density


def grid_shape_for_count(count: int, vertical_aspect: float = 1.2) -> tuple[int, int, int]:
    """Return a compact near-square grid with slightly more vertical layers."""

    count = int(count)
    vertical_aspect = _finite_positive(vertical_aspect, "vertical_aspect")
    if count < 1:
        raise ValueError("count must be positive")
    lateral = max(1, math.ceil((count / vertical_aspect) ** (1.0 / 3.0)))
    vertical = math.ceil(count / (lateral * lateral))
    return lateral, lateral, vertical


def _random_quaternion_xyzw(rng: np.random.Generator) -> np.ndarray:
    """Uniform random unit quaternion, returned in PhysX XYZW order."""

    u1, u2, u3 = rng.random(3)
    return np.asarray(
        (
            math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2),
            math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2),
            math.sqrt(u1) * math.sin(2.0 * math.pi * u3),
            math.sqrt(u1) * math.cos(2.0 * math.pi * u3),
        ),
        dtype=np.float64,
    )


def make_initial_grain_poses(
    *,
    count: int,
    center: tuple[float, float, float],
    nominal_radius: float,
    spacing_scale: float,
    seed: int,
    jitter_radius_fraction: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Create deterministic grid positions and random grain orientations."""

    radius = _finite_positive(nominal_radius, "nominal_radius")
    spacing_scale = _finite_positive(spacing_scale, "spacing_scale")
    if spacing_scale < 2.0:
        raise ValueError("spacing_scale must be at least 2.0")
    jitter_radius_fraction = _finite_nonnegative(
        jitter_radius_fraction, "jitter_radius_fraction"
    )
    center_array = np.asarray(center, dtype=np.float64)
    if center_array.shape != (3,) or not np.isfinite(center_array).all():
        raise ValueError("center must contain exactly three finite values")

    nx, ny, nz = grid_shape_for_count(count)
    spacing = spacing_scale * radius
    axes = [
        (np.arange(length, dtype=np.float64) - 0.5 * (length - 1)) * spacing
        for length in (nx, ny, nz)
    ]
    candidates = np.asarray(
        [(x, y, z) for z in axes[2] for y in axes[1] for x in axes[0]],
        dtype=np.float64,
    )
    # If the last layer is partial, retain its most central cells so the charge
    # remains balanced around the funnel axis.
    order = np.lexsort(
        (
            np.arctan2(candidates[:, 1], candidates[:, 0]),
            candidates[:, 0] ** 2 + candidates[:, 1] ** 2,
            candidates[:, 2],
        )
    )
    positions = candidates[order[: int(count)]] + center_array
    rng = np.random.default_rng(int(seed))
    jitter = jitter_radius_fraction * radius
    if jitter > 0.0:
        positions += rng.uniform(-jitter, jitter, size=positions.shape)
    orientations = np.asarray(
        [_random_quaternion_xyzw(rng) for _ in range(int(count))],
        dtype=np.float64,
    )
    return positions, orientations, (nx, ny, nz)


def make_funnel_grain_poses(
    *,
    count: int,
    funnel_bottom_z: float,
    funnel_height: float,
    outlet_radius: float,
    cone_half_angle_degrees: float,
    nominal_radius: float,
    envelope_radius_scale: float,
    spacing_scale: float,
    seed: int,
    jitter_radius_fraction: float = 0.04,
    support_top_z: float | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Pack non-overlapping grain centers inside the conical hopper.

    ``envelope_radius_scale`` is the largest distance from a rigid body's
    origin to any collider surface, divided by nominal radius.  Using it for
    both the wall margin and lattice spacing keeps randomly oriented trimers
    out of the funnel wall at initialization.
    """

    count = int(count)
    if count < 1:
        raise ValueError("count must be positive")
    radius = _finite_positive(nominal_radius, "nominal_radius")
    height = _finite_positive(funnel_height, "funnel_height")
    outlet = _finite_positive(outlet_radius, "outlet_radius")
    envelope_scale = _finite_positive(envelope_radius_scale, "envelope_radius_scale")
    spacing_scale = _finite_positive(spacing_scale, "spacing_scale")
    jitter_fraction = _finite_nonnegative(
        jitter_radius_fraction, "jitter_radius_fraction"
    )
    half_angle = math.radians(float(cone_half_angle_degrees))
    if not 0.0 < half_angle < 0.5 * math.pi:
        raise ValueError("cone_half_angle_degrees must be in (0, 90)")
    envelope = envelope_scale * radius
    jitter = jitter_fraction * radius
    spacing = spacing_scale * radius
    if spacing <= 2.0 * (envelope + jitter):
        raise ValueError(
            "spacing_scale is too small for the grain envelope and jitter"
        )

    bottom = float(funnel_bottom_z)
    support_top = bottom if support_top_z is None else float(support_top_z)
    if not math.isfinite(support_top) or support_top < bottom:
        raise ValueError("support_top_z must be finite and at or above funnel_bottom_z")
    z_min = support_top + envelope + jitter
    z_max = bottom + height - envelope - jitter
    if z_min > z_max:
        raise ValueError("funnel is too short for the selected grain envelope")
    z_values = np.arange(z_min, z_max + 0.25 * spacing, spacing, dtype=np.float64)
    top_radius = outlet + height * math.tan(half_angle)
    xy_limit = top_radius - envelope - jitter
    half_cells = int(math.floor(xy_limit / spacing))
    axis = np.arange(-half_cells, half_cells + 1, dtype=np.float64) * spacing
    candidates: list[tuple[float, float, float]] = []
    maximum_layer_count = 0
    for z_value in z_values:
        wall_radius = outlet + (float(z_value) - bottom) * math.tan(half_angle)
        allowed_radius = wall_radius - envelope - jitter
        layer = [
            (float(x), float(y), float(z_value))
            for y in axis
            for x in axis
            if x * x + y * y <= allowed_radius * allowed_radius
        ]
        layer.sort(key=lambda value: (value[0] ** 2 + value[1] ** 2, math.atan2(value[1], value[0])))
        maximum_layer_count = max(maximum_layer_count, len(layer))
        candidates.extend(layer)
    if len(candidates) < count:
        raise ValueError(
            f"funnel lattice holds only {len(candidates)} grains; requested {count}. "
            "Reduce spacing/envelope or particle count."
        )

    rng = np.random.default_rng(int(seed))
    positions = np.asarray(candidates[:count], dtype=np.float64)
    if jitter > 0.0:
        positions += rng.uniform(-jitter, jitter, size=positions.shape)
    orientations = np.asarray(
        [_random_quaternion_xyzw(rng) for _ in range(count)], dtype=np.float64
    )
    return positions, orientations, (maximum_layer_count, 1, len(z_values))


def create_rigid_physics_material(
    stage,
    path: str,
    *,
    static_friction: float,
    dynamic_friction: float,
    restitution: float,
):
    """Create the shared contact material used by every grain collider."""

    static_friction = _finite_nonnegative(static_friction, "static_friction")
    dynamic_friction = _finite_nonnegative(dynamic_friction, "dynamic_friction")
    restitution = _finite_nonnegative(restitution, "restitution")
    if dynamic_friction > static_friction:
        raise ValueError("dynamic_friction cannot exceed static_friction")
    if restitution > 1.0:
        raise ValueError("restitution cannot exceed one")

    material = UsdShade.Material.Define(stage, path)
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr().Set(static_friction)
    physics.CreateDynamicFrictionAttr().Set(dynamic_friction)
    physics.CreateRestitutionAttr().Set(restitution)
    physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    # max prevents a low default apparatus material from silently weakening
    # the calibrated particle coefficient.
    physx.CreateFrictionCombineModeAttr().Set("max")
    physx.CreateRestitutionCombineModeAttr().Set("max")
    return material


@dataclass
class RigidPowderCloud:
    """Handle for batched rigid-body pose readback through PhysX tensors."""

    root_path: str
    body_pattern: str
    count: int
    nominal_radius: float
    physical_grain_mass_kg: float
    grain_mass_kg: float
    numerical_mass_scale: float
    shape: str
    grid_shape: tuple[int, int, int]
    collision_volume_ratio: float
    shape_counts: dict[str, int]
    shape_labels: np.ndarray
    envelope_radii_m: np.ndarray
    _view: Any = None
    _indices: Any = None
    _tensor_device: str | None = None

    def initialize_physics_view(self) -> None:
        simulation_view = PhysxManager.get_physics_sim_view()
        if simulation_view is None:
            raise RuntimeError("Isaac Lab did not initialize its PhysX simulation view")
        self._view = simulation_view.create_rigid_body_view(self.body_pattern)
        if self._view.count != self.count or not self._view.check():
            raise RuntimeError(
                "Invalid powder rigid-body view: "
                f"pattern={self.body_pattern!r}, expected={self.count}, "
                f"actual={self._view.count}"
            )
        transforms = self._view.get_transforms()
        self._tensor_device = str(transforms.device)
        self._indices = wp.array(
            np.arange(self.count, dtype=np.int32),
            dtype=wp.int32,
            device=self._tensor_device,
        )
        print(
            f"[RigidPowder] tensor view ready: count={self._view.count}, "
            f"max_shapes={self._view.max_shapes}, device={self._tensor_device}, "
            f"pattern={self.body_pattern}",
            flush=True,
        )

    def positions(self) -> np.ndarray:
        return self.poses()[:, :3]

    def poses(self) -> np.ndarray:
        """Return body position and XYZW orientation as an ``(N, 7)`` copy."""

        if self._view is None:
            raise RuntimeError("initialize_physics_view() must be called after sim.reset()")
        transforms = self._view.get_transforms()
        values = np.asarray(transforms.numpy(), dtype=np.float64).reshape(self.count, 7)
        return values.copy()

    def velocities(self) -> np.ndarray:
        if self._view is None:
            raise RuntimeError("initialize_physics_view() must be called after sim.reset()")
        values = np.asarray(self._view.get_velocities().numpy(), dtype=np.float64)
        return values.reshape(self.count, 6).copy()

    def runtime_mass_properties(self) -> tuple[np.ndarray, np.ndarray]:
        """Read initialized masses and COM inertias in the body-prim frame.

        PhysX tensors 110 returns column-major 3x3 inertia matrices. Read only;
        do not overwrite the engine's shape-derived mass distribution.
        """
        if self._view is None:
            raise RuntimeError("initialize_physics_view() must be called first")
        masses = np.asarray(self._view.get_masses().numpy(), dtype=np.float64)
        flat = np.asarray(self._view.get_inertias().numpy(), dtype=np.float64)
        return masses.reshape(self.count).copy(), flat.reshape(-1, 3, 3).transpose(0, 2, 1).copy()

    def zero_velocities(self, mask: np.ndarray) -> int:
        """Clear linear and angular velocity for the selected rigid grains."""

        if self._view is None or self._tensor_device is None:
            raise RuntimeError("powder physics view is not initialized")
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != (self.count,):
            raise ValueError(f"mask must have shape ({self.count},)")
        if not np.any(selected):
            return 0
        indices_cpu = np.arange(self.count, dtype=np.int32)
        velocity_values = np.asarray(self._view.get_velocities().numpy(), dtype=np.float32)
        velocity_values = velocity_values.reshape(self.count, 6)
        velocity_values[selected] = 0.0
        velocities = wp.array(
            velocity_values,
            dtype=wp.float32,
            device=self._tensor_device,
        )
        indices = wp.array(
            indices_cpu,
            dtype=wp.int32,
            device=self._tensor_device,
        )
        self._view.set_velocities(velocities, indices)
        return int(np.count_nonzero(selected))

    def make_wrench_tensors(
        self, forces_xyz: np.ndarray, torques_xyz: np.ndarray
    ) -> tuple[Any, Any]:
        if self._view is None or self._tensor_device is None:
            raise RuntimeError("powder physics view is not initialized")
        forces = np.asarray(forces_xyz, dtype=np.float32)
        torques = np.asarray(torques_xyz, dtype=np.float32)
        expected = (self.count, 3)
        if forces.shape != expected or torques.shape != expected:
            raise ValueError(f"forces and torques must both have shape {expected}")
        return (
            wp.array(forces, dtype=wp.vec3, device=self._tensor_device),
            wp.array(torques, dtype=wp.vec3, device=self._tensor_device),
        )

    def apply_wrench_tensors(self, force_tensor: Any, torque_tensor: Any) -> None:
        if self._view is None or self._indices is None:
            raise RuntimeError("powder physics view is not initialized")
        self._view.apply_forces_and_torques_at_position(
            force_tensor,
            torque_tensor,
            None,
            self._indices,
            True,
        )


def create_rigid_powder(
    stage,
    *,
    positions: np.ndarray,
    orientations_xyzw: np.ndarray,
    nominal_radius: float,
    density: float,
    static_friction: float,
    dynamic_friction: float,
    restitution: float,
    linear_damping: float,
    angular_damping: float,
    maximum_depenetration_velocity: float,
    numerical_mass_scale: float = 1.0,
    initialize_triangle_trimers_horizontal: bool = False,
    shape: str = "dumbbell",
    trimer_fraction: float = 0.0,
    shape_seed: int = 0,
    lobe_radius_scale: float = 0.76,
    lobe_center_separation_scale: float = 0.48,
    color: tuple[float, float, float] = (0.92, 0.62, 0.18),
    root_path: str = "/World/AoR/RigidPowder",
    grid_shape: tuple[int, int, int] = (1, 1, 1),
) -> RigidPowderCloud:
    """Author independent rigid grains and return their tensor-view handle."""

    positions = np.asarray(positions, dtype=np.float64)
    orientations = np.asarray(orientations_xyzw, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("positions must be a finite (N, 3) array")
    if orientations.shape != (positions.shape[0], 4) or not np.isfinite(orientations).all():
        raise ValueError("orientations_xyzw must be a finite (N, 4) array")
    count = int(positions.shape[0])
    if count < 1:
        raise ValueError("at least one rigid grain is required")

    radius = _finite_positive(nominal_radius, "nominal_radius")
    density = _finite_positive(density, "density")
    linear_damping = _finite_nonnegative(linear_damping, "linear_damping")
    angular_damping = _finite_nonnegative(angular_damping, "angular_damping")
    maximum_depenetration_velocity = _finite_positive(
        maximum_depenetration_velocity, "maximum_depenetration_velocity"
    )
    numerical_mass_scale = _finite_positive(
        numerical_mass_scale, "numerical_mass_scale"
    )
    lobe_radius_scale = _finite_positive(lobe_radius_scale, "lobe_radius_scale")
    separation_scale = _finite_nonnegative(
        lobe_center_separation_scale, "lobe_center_separation_scale"
    )
    if shape not in {"sphere", "dumbbell", "triangle_trimer", "sphere_trimer_mix"}:
        raise ValueError(
            "shape must be sphere, dumbbell, triangle_trimer, or sphere_trimer_mix"
        )
    if shape == "dumbbell" and separation_scale >= 2.0 * lobe_radius_scale:
        raise ValueError(
            "dumbbell lobes must overlap; require separation_scale < "
            "2 * lobe_radius_scale"
        )
    color_array = np.asarray(color, dtype=np.float64)
    if color_array.shape != (3,) or not np.isfinite(color_array).all():
        raise ValueError("color must contain three finite values")

    root = Sdf.Path(root_path)
    if stage.GetPrimAtPath(root).IsValid():
        raise RuntimeError(f"Rigid powder root already exists: {root}")
    UsdGeom.Xform.Define(stage, root)
    material_path = root.AppendChild("PhysicsMaterial")
    create_rigid_physics_material(
        stage,
        str(material_path),
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
        restitution=restitution,
    )

    trimer_fraction = float(trimer_fraction)
    if not math.isfinite(trimer_fraction) or not 0.0 <= trimer_fraction <= 1.0:
        raise ValueError("trimer_fraction must be in [0, 1]")
    if shape != "sphere_trimer_mix" and trimer_fraction not in {0.0, 1.0}:
        raise ValueError("trimer_fraction is only used by sphere_trimer_mix")

    shape_labels = np.full(count, shape, dtype=object)
    if shape == "sphere_trimer_mix":
        shape_labels[:] = "sphere"
        trimer_count = int(round(count * trimer_fraction))
        selected = np.random.default_rng(int(shape_seed)).permutation(count)[:trimer_count]
        shape_labels[selected] = "triangle_trimer"
    elif shape == "triangle_trimer":
        trimer_count = count
    else:
        trimer_count = 0
    shape_counts = {
        "sphere": int(np.count_nonzero(shape_labels == "sphere")),
        "triangle_trimer": int(np.count_nonzero(shape_labels == "triangle_trimer")),
        "dumbbell": int(np.count_nonzero(shape_labels == "dumbbell")),
    }
    if bool(initialize_triangle_trimers_horizontal) and np.any(
        shape_labels == "triangle_trimer"
    ):
        # A poured planar clump first settles approximately flat in the hopper.
        # Random yaw preserves azimuthal isotropy without introducing a violent
        # population of edge-standing clumps at the first simulation step.
        trimers = shape_labels == "triangle_trimer"
        yaw_rng = np.random.default_rng(int(shape_seed) + 2_000_003)
        yaw = yaw_rng.uniform(-math.pi, math.pi, size=int(np.count_nonzero(trimers)))
        orientations = orientations.copy()
        orientations[trimers, 0] = 0.0
        orientations[trimers, 1] = 0.0
        orientations[trimers, 2] = np.sin(0.5 * yaw)
        orientations[trimers, 3] = np.cos(0.5 * yaw)

    physical_grain_mass = nominal_sphere_mass_kg(radius, density)
    grain_mass = physical_grain_mass * numerical_mass_scale
    lobe_radius = radius * lobe_radius_scale
    half_separation = 0.5 * radius * separation_scale
    if shape == "dumbbell":
        separation = 2.0 * half_separation
        one_lobe_volume = (4.0 / 3.0) * math.pi * lobe_radius**3
        overlap_volume = (
            math.pi
            * (4.0 * lobe_radius + separation)
            * (2.0 * lobe_radius - separation) ** 2
            / 12.0
        )
        nominal_volume = (4.0 / 3.0) * math.pi * radius**3
        collision_volume_ratio = (
            2.0 * one_lobe_volume - overlap_volume
        ) / nominal_volume
    else:
        # Sphere and tangent three-sphere clumps are exactly volume matched.
        collision_volume_ratio = 1.0
    trimer_lobe_radius = radius / math.pow(3.0, 1.0 / 3.0)
    trimer_center_radius = 2.0 * trimer_lobe_radius / math.sqrt(3.0)
    envelope_radii = np.full(count, radius, dtype=np.float64)
    envelope_radii[shape_labels == "triangle_trimer"] = (
        trimer_center_radius + trimer_lobe_radius
    )
    envelope_radii[shape_labels == "dumbbell"] = lobe_radius + half_separation
    for index, (position, quaternion) in enumerate(zip(positions, orientations)):
        body_path = root.AppendChild(f"Grain_{index:05d}")
        grain_shape = str(shape_labels[index])
        if grain_shape == "sphere":
            body = UsdGeom.Sphere.Define(stage, body_path)
            body.CreateRadiusAttr().Set(radius)
            collider_prims = [body.GetPrim()]
            body_prim = body.GetPrim()
            body.CreateDisplayColorAttr().Set([Gf.Vec3f(*map(float, color_array))])
        elif grain_shape == "dumbbell":
            body = UsdGeom.Xform.Define(stage, body_path)
            body_prim = body.GetPrim()
            collider_prims = []
            for lobe_index, offset in enumerate((-half_separation, half_separation)):
                lobe = UsdGeom.Sphere.Define(stage, body_path.AppendChild(f"Lobe_{lobe_index}"))
                lobe.CreateRadiusAttr().Set(lobe_radius)
                UsdGeom.Xformable(lobe.GetPrim()).AddTranslateOp().Set(
                    Gf.Vec3d(float(offset), 0.0, 0.0)
                )
                lobe.CreateDisplayColorAttr().Set(
                    [Gf.Vec3f(*map(float, color_array))]
                )
                collider_prims.append(lobe.GetPrim())
        else:
            body = UsdGeom.Xform.Define(stage, body_path)
            body_prim = body.GetPrim()
            collider_prims = []
            for lobe_index in range(3):
                angle = 2.0 * math.pi * lobe_index / 3.0
                offset = (
                    trimer_center_radius * math.cos(angle),
                    trimer_center_radius * math.sin(angle),
                    0.0,
                )
                lobe = UsdGeom.Sphere.Define(
                    stage, body_path.AppendChild(f"Lobe_{lobe_index}")
                )
                lobe.CreateRadiusAttr().Set(trimer_lobe_radius)
                UsdGeom.Xformable(lobe.GetPrim()).AddTranslateOp().Set(
                    Gf.Vec3d(*map(float, offset))
                )
                lobe.CreateDisplayColorAttr().Set(
                    [Gf.Vec3f(*map(float, color_array))]
                )
                collider_prims.append(lobe.GetPrim())

        xform = UsdGeom.Xformable(body_prim)
        xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
        qx, qy, qz, qw = map(float, quaternion)
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(
            Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz))
        )

        rigid = UsdPhysics.RigidBodyAPI.Apply(body_prim)
        rigid.CreateRigidBodyEnabledAttr().Set(True)
        mass = UsdPhysics.MassAPI.Apply(body_prim)
        mass.CreateMassAttr().Set(grain_mass)
        physx_body = PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim)
        physx_body.CreateLinearDampingAttr().Set(linear_damping)
        physx_body.CreateAngularDampingAttr().Set(angular_damping)
        physx_body.CreateEnableCCDAttr().Set(True)
        physx_body.CreateMaxDepenetrationVelocityAttr().Set(
            maximum_depenetration_velocity
        )

        for collider_prim in collider_prims:
            UsdPhysics.CollisionAPI.Apply(collider_prim).CreateCollisionEnabledAttr().Set(True)
            physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(collider_prim)
            # Isaac's centimetre-scale defaults are too generous for a 1 mm
            # grain.  Keep the contact shell at 5% of nominal diameter.
            physx_collision.CreateRestOffsetAttr().Set(0.0)
            physx_collision.CreateContactOffsetAttr().Set(0.1 * radius)
            physicsUtils.add_physics_material_to_prim(
                stage, collider_prim, material_path
            )

    body_pattern = f"{root_path}/Grain_*"
    print(
        f"[RigidPowder] authored {count} independent {shape} bodies "
        f"(sphere={shape_counts['sphere']}, trimer={shape_counts['triangle_trimer']}, "
        f"dumbbell={shape_counts['dumbbell']}); "
        f"nominal_radius={1000.0 * radius:.3f}mm, "
        f"physical_mass/grain={1.0e6 * physical_grain_mass:.6f}mg, "
        f"numerical_mass_scale={numerical_mass_scale:g}, "
        f"physical_total_mass={1000.0 * count * physical_grain_mass:.3f}g, "
        f"collision_volume/nominal={collision_volume_ratio:.3f}, "
        f"mu_s={static_friction}, mu_d={dynamic_friction}, "
        f"linear_damping={linear_damping}, angular_damping={angular_damping}",
        flush=True,
    )
    return RigidPowderCloud(
        root_path=root_path,
        body_pattern=body_pattern,
        count=count,
        nominal_radius=radius,
        physical_grain_mass_kg=physical_grain_mass,
        grain_mass_kg=grain_mass,
        numerical_mass_scale=numerical_mass_scale,
        shape=shape,
        grid_shape=tuple(map(int, grid_shape)),
        collision_volume_ratio=float(collision_volume_ratio),
        shape_counts=shape_counts,
        shape_labels=shape_labels.copy(),
        envelope_radii_m=envelope_radii,
    )
