"""Target contact-pair friction and its PhysX material encoding.

Public parameters are effective pair coefficients, not the encoded material
values. A single powder species and one apparatus surface are assumed per run.
"""
from __future__ import annotations

import math


WALL_PARAMETER = "apparatus_static_friction"
PAIR_PROTOCOL = "independent-pair-friction-v1"


def resolve_contact_friction(parameters: dict) -> dict:
    ps = float(parameters["static_friction"])
    pd = float(parameters["dynamic_friction"])
    if not all(math.isfinite(x) and x >= 0 for x in (ps, pd)) or pd > ps:
        raise ValueError("invalid particle friction coefficients")
    if WALL_PARAMETER not in parameters:
        if "measurement_plate_static_friction" in parameters:
            raise ValueError("measurement plate override requires apparatus_static_friction")
        return {"model": "legacy-max", "combine_mode": "max"}
    ws = float(parameters[WALL_PARAMETER])
    ratio = float(parameters["dynamic_static_ratio"])
    if not math.isfinite(ws) or ws < 0 or not 0 < ratio <= 1:
        raise ValueError("invalid apparatus friction or shared dynamic/static ratio")
    if ps <= 0 or pd <= 0 or not math.isclose(pd, ps * ratio, rel_tol=1e-10):
        raise ValueError("pair encoding requires positive particle friction and pd=ps*ratio")
    wd = ws * ratio
    # multiply(sqrt(p), sqrt(p)) = p; multiply(sqrt(p), w/sqrt(p)) = w.
    # Sharing the dynamic/static ratio keeps BOTH material pairs mu_d <= mu_s.
    pms, pmd = math.sqrt(ps), math.sqrt(pd)
    wms, wmd = ws / pms, wd / pmd
    resolved = {
        "model": PAIR_PROTOCOL,
        "combine_mode": "multiply",
        "dynamic_ratio_policy": "shared_with_particle_pair",
        "particle_particle": {"static_friction": ps, "dynamic_friction": pd},
        "particle_apparatus": {"static_friction": ws, "dynamic_friction": wd},
        "particle_material": {"static_friction": pms, "dynamic_friction": pmd},
        "apparatus_material": {"static_friction": wms, "dynamic_friction": wmd},
    }
    if "measurement_plate_static_friction" in parameters:
        ms = float(parameters["measurement_plate_static_friction"])
        if not math.isfinite(ms) or ms < 0:
            raise ValueError("invalid measurement plate friction")
        resolved["particle_measurement_plate"] = {"static_friction": ms, "dynamic_friction": ms * ratio}
        resolved["measurement_plate_material"] = {"static_friction": ms / pms, "dynamic_friction": ms * ratio / pmd}
        resolved["surface_override_protocol"] = "measurement-plate-only-v1"
    return resolved


def bind_contact_friction(stage, powder_root: str, parameters: dict) -> dict:
    """Bind every AoR apparatus collider and re-encode powder before sim.reset."""
    resolved = resolve_contact_friction(parameters)
    if resolved["model"] == "legacy-max":
        return resolved
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

    powder_path = f"{powder_root}/PhysicsMaterial"
    wall_path = "/World/AoR/ApparatusPhysicsMaterial"
    plate_path = "/World/AoR/MeasurementPlatePhysicsMaterial"
    materials = [(powder_path, "particle_material"), (wall_path, "apparatus_material")]
    if "measurement_plate_material" in resolved:
        materials.append((plate_path, "measurement_plate_material"))
    for path, key in materials:
        material = UsdShade.Material.Define(stage, path)
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr().Set(resolved[key]["static_friction"])
        physics.CreateDynamicFrictionAttr().Set(resolved[key]["dynamic_friction"])
        physics.CreateRestitutionAttr().Set(float(parameters["restitution"]))
        physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        physx.CreateFrictionCombineModeAttr().Set("multiply")
        physx.CreateRestitutionCombineModeAttr().Set("max")
    wall = UsdShade.Material.Get(stage, wall_path)
    paths = []
    plate_paths = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/AoR")):
        path = str(prim.GetPath())
        if path == powder_root or path.startswith(powder_root + "/"):
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            selected_material = wall
            if "measurement_plate_material" in resolved and (
                path == "/World/AoR/MeasurementPlate" or path.startswith("/World/AoR/MeasurementPlate/")
            ):
                selected_material = UsdShade.Material.Get(stage, plate_path)
                plate_paths.append(path)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                selected_material, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
            paths.append(path)
    if not paths:
        raise RuntimeError("no AoR apparatus colliders were bound")
    resolved["apparatus_collider_paths"] = paths
    if "measurement_plate_material" in resolved:
        if plate_paths != ["/World/AoR/MeasurementPlate"]:
            raise RuntimeError(f"unexpected measurement plate colliders: {plate_paths}")
        resolved["measurement_plate_override_collider_paths"] = plate_paths
    return resolved
