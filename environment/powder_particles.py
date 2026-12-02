"""PBD solid-particle powder creation utilities."""

import numpy as np
from omni.physx.scripts import particleUtils, physicsUtils
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics


def _positive_vector(values, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain exactly 3 finite values")
    if np.any(values <= 0.0):
        raise ValueError(f"{name} must contain only positive values")
    return values


def _make_grid(center, size, spacing) -> list:
    """Generate a centered 3-D particle grid in stage coordinates."""
    center = np.asarray(center, dtype=np.float64)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("center must contain exactly 3 finite values")

    size = _positive_vector(size, "size")
    counts = np.maximum(np.floor(size / spacing).astype(int), 1)
    axes = [
        (np.arange(count, dtype=np.float64) - (count - 1) / 2.0) * spacing
        for count in counts
    ]

    return [
        Gf.Vec3f(*(center + np.array([x, y, z], dtype=np.float64)))
        for z in axes[2]
        for y in axes[1]
        for x in axes[0]
    ]


def create_powder_particles(
    stage,
    physics_scene_path: str,
    center=(0.0, 0.0, 1.01),#粒子释放中心位置
    size=(0.15, 0.15, 0.15),#粒子体积
    particle_radius=0.00015, #半径
    density=1200.0,#密度 kg/m^3
    friction=0.6,#(粒子-勺子)
    particle_friction_scale=1.0,#粒子间阻力相较于粒子-勺子的比例
    damping=0.05,#阻尼 用来描述空气阻力，颗粒内部碰撞 微观形变 滚动阻力等难以建模的能量消耗
    gravity_scale=1.0,
    cohesion=0.0,
    adhesion=0.0,
    particle_adhesion_scale=1.0,
    adhesion_offset_scale=0.0,
    spacing_scale=2.0,
    color=(0, 0.65, 0.70),
    root_path="/World/Powder",
):
    """Create a self-colliding solid PBD particle set.

    Position, size and particle_radius use the same stage-coordinate units as
    the spoon pose. Density is expressed in kg/m^3.
    """
    particle_radius = float(particle_radius)
    density = float(density)
    friction = float(friction)
    particle_friction_scale = float(particle_friction_scale)
    damping = float(damping)
    gravity_scale = float(gravity_scale)
    cohesion = float(cohesion)
    adhesion = float(adhesion)
    particle_adhesion_scale = float(particle_adhesion_scale)
    adhesion_offset_scale = float(adhesion_offset_scale)
    spacing_scale = float(spacing_scale)

    if not np.isfinite(particle_radius) or particle_radius <= 0.0:
        raise ValueError("particle_radius must be positive and finite")
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("density must be positive and finite")
    if not 0.0 <= friction <= 1.0:
        raise ValueError("friction must be in [0, 1]")
    if (
        not np.isfinite(particle_friction_scale)
        or particle_friction_scale < 0.0
    ):
        raise ValueError(
            "particle_friction_scale must be non-negative and finite"
        )
    if not 0.0 <= damping <= 1.0:
        raise ValueError("damping must be in [0, 1]")
    if not np.isfinite(gravity_scale):
        raise ValueError("gravity_scale must be finite")
    for value, name in (
        (cohesion, "cohesion"),
        (adhesion, "adhesion"),
        (particle_adhesion_scale, "particle_adhesion_scale"),
        (adhesion_offset_scale, "adhesion_offset_scale"),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be non-negative and finite")
    if not np.isfinite(spacing_scale) or spacing_scale < 2.0:
        raise ValueError("spacing_scale must be finite and at least 2.0")

    root_path = Sdf.Path(root_path)
    if stage.GetPrimAtPath(root_path).IsValid():
        raise RuntimeError(f"Powder prim already exists: {root_path}")

    UsdGeom.Xform.Define(stage, root_path)
    system_path = root_path.AppendChild("ParticleSystem")
    material_path = root_path.AppendChild("ParticleMaterial")
    particles_path = root_path.AppendChild("Particles")

    # Author the complete Isaac Sim 6 particle-system schema through the
    # version-matched helper. PBD requires both rigid-contact and
    # particle-contact offset pairs to be valid before simulation starts.
    particle_contact_offset = particle_radius / 0.99
    particle_system = particleUtils.add_physx_particle_system(
        stage=stage,
        particle_system_path=system_path,
        particle_system_enabled=True,
        simulation_owner=Sdf.Path(physics_scene_path),
        contact_offset=particle_contact_offset,
        rest_offset=particle_radius,
        particle_contact_offset=particle_contact_offset,
        solid_rest_offset=particle_radius,
        fluid_rest_offset=0.0,
        enable_ccd=True,
        solver_position_iterations=8,
        global_self_collision_enabled=True,
        non_particle_collision_enabled=True,
    )

    particleUtils.add_pbd_particle_material(
        stage,
        material_path,
        density=density,
        friction=friction,
        damping=damping,
    )
    pbd_material = PhysxSchema.PhysxPBDMaterialAPI.Get(
        stage,
        material_path,
    )
    if not pbd_material:
        pbd_material = PhysxSchema.PhysxPBDMaterialAPI.Apply(
            stage.GetPrimAtPath(material_path)
        )
    pbd_material.CreateParticleFrictionScaleAttr().Set(
        particle_friction_scale
    )
    # Make the intended response to PhysicsScene gravity explicit.
    pbd_material.CreateGravityScaleAttr().Set(gravity_scale)
    pbd_material.CreateCohesionAttr().Set(cohesion)
    pbd_material.CreateAdhesionAttr().Set(adhesion)
    pbd_material.CreateParticleAdhesionScaleAttr().Set(
        particle_adhesion_scale
    )
    pbd_material.CreateAdhesionOffsetScaleAttr().Set(
        adhesion_offset_scale
    )
    physicsUtils.add_physics_material_to_prim(
        stage,
        particle_system.GetPrim(),
        material_path,
    )

    # A small gap avoids starting the simulation with overlapping particles.
    spacing = spacing_scale * particle_radius
    positions = _make_grid(center, size, spacing)
    velocities = [Gf.Vec3f(0.0) for _ in positions]

    widths = [2.0 * particle_radius] * len(positions)
    points = particleUtils.add_physx_particleset_points(
        stage=stage,
        path=particles_path,
        positions_list=positions,
        velocities_list=velocities,
        widths_list=widths,
        particle_system_path=system_path,
        self_collision=True,
        fluid=False,
        particle_group=0,
        particle_mass=0.0,
        density=density,
    )
    points.CreateDisplayColorAttr().Set(
        [Gf.Vec3f(*np.asarray(color, dtype=np.float64))]
    )

    # Density on the particle set takes precedence when PhysX computes mass.
    UsdPhysics.MassAPI.Apply(points.GetPrim()).CreateDensityAttr().Set(density)

    particle_api = PhysxSchema.PhysxParticleAPI.Get(
        stage,
        particles_path,
    )
    if not particle_api:
        raise RuntimeError(
            f"PhysxParticleAPI missing after helper call: {particles_path}"
        )
    relationship_targets = particle_api.GetParticleSystemRel().GetTargets()
    simulation_owner_targets = (
        particle_system.GetSimulationOwnerRel().GetTargets()
    )
    if relationship_targets != [system_path]:
        raise RuntimeError(
            "Invalid powder ParticleSystem relationship: "
            f"expected {[system_path]}, got {relationship_targets}"
        )
    expected_owner = [Sdf.Path(physics_scene_path)]
    if simulation_owner_targets != expected_owner:
        raise RuntimeError(
            "Invalid ParticleSystem SimulationOwner relationship: "
            f"expected {expected_owner}, got {simulation_owner_targets}"
        )
    if not stage.GetPrimAtPath(system_path).IsValid():
        raise RuntimeError(f"ParticleSystem prim is invalid: {system_path}")

    print(
        f"[Powder] Created {len(positions)} solid PBD particles at "
        f"{particles_path}; system={relationship_targets[0]}; "
        f"simulation_owner={simulation_owner_targets[0]}"
    )
    print(
        f"[Powder] friction={friction}, "
        f"particle_friction_scale={particle_friction_scale}, "
        f"effective_particle_friction="
        f"{friction * particle_friction_scale}"
    )
    return points

