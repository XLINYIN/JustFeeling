"""Independent effective grain/grain and grain/spoon contact coefficients.

Only material coefficients are encoded; public powder parameters remain effective
contact-pair coefficients. USD imports are lazy so the algebra is CPU-testable.
"""
from __future__ import annotations

import math
import hashlib

PAIR_PROTOCOL = "independent-powder-spoon-friction-v1"
SURFACE_FIELDS = {"contact_surface_static_friction", "contact_surface_dynamic_friction"}


def resolve_contact_pair_friction(parameters: dict) -> dict:
    ps = float(parameters["static_friction"])
    pd = float(parameters["dynamic_friction"])
    if not all(math.isfinite(x) and x >= 0 for x in (ps, pd)) or pd > ps:
        raise ValueError("invalid powder contact friction")
    present = {name for name in SURFACE_FIELDS if parameters.get(name) is not None}
    if not present:
        return {"model": "legacy-max", "combine_mode": "max",
                "particle_material": {"static_friction": ps, "dynamic_friction": pd}}
    if present != SURFACE_FIELDS:
        raise ValueError("both contact_surface_static_friction and contact_surface_dynamic_friction are required")
    ss = float(parameters["contact_surface_static_friction"])
    sd = float(parameters["contact_surface_dynamic_friction"])
    if not all(math.isfinite(x) and x >= 0 for x in (ss, sd)) or sd > ss:
        raise ValueError("invalid powder-spoon contact friction")
    if ps <= 0 or pd <= 0:
        raise ValueError("independent friction encoding requires positive powder friction")
    if not math.isclose(sd, ss * pd / ps, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("powder-spoon and powder-powder contacts must share the dynamic/static ratio")
    pms, pmd = math.sqrt(ps), math.sqrt(pd)
    return {
        "model": PAIR_PROTOCOL,
        "combine_mode": "multiply",
        "dynamic_ratio_policy": "shared_with_particle_pair",
        "particle_particle": {"static_friction": ps, "dynamic_friction": pd},
        "particle_spoon": {"static_friction": ss, "dynamic_friction": sd},
        "particle_material": {"static_friction": pms, "dynamic_friction": pmd},
        "spoon_material": {"static_friction": ss / pms, "dynamic_friction": sd / pmd},
    }


def bind_contact_pair_friction(stage, powder_material_path: str, spoon_path: str,
                               spoon_material_path: str, parameters: dict) -> dict:
    """Author per-environment material overrides without editing shared assets."""
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

    result = resolve_contact_pair_friction(parameters)
    materials = [(powder_material_path, "particle_material")]
    if result["model"] != "legacy-max":
        materials.append((spoon_material_path, "spoon_material"))
    for path, key in materials:
        material = UsdShade.Material.Define(stage, path)
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr().Set(result[key]["static_friction"])
        physics.CreateDynamicFrictionAttr().Set(result[key]["dynamic_friction"])
        physics.CreateRestitutionAttr().Set(float(parameters["restitution"]))
        physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        physx.CreateFrictionCombineModeAttr().Set(result["combine_mode"])
        physx.CreateRestitutionCombineModeAttr().Set("max")
    if result["model"] == "legacy-max":
        # Legacy configurations leave the asset's original spoon material alone.
        return result
    spoon_prim = stage.GetPrimAtPath(spoon_path)
    if not spoon_prim.IsValid():
        raise RuntimeError(f"spoon not found: {spoon_path}")
    material = UsdShade.Material.Get(stage, spoon_material_path)
    paths = []
    for prim in Usd.PrimRange(spoon_prim):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
            paths.append(str(prim.GetPath()))
    if not paths:
        raise RuntimeError(f"no spoon colliders found: {spoon_path}")
    result["spoon_collider_paths"] = paths
    return result


def inspect_contact_pair_friction(stage, powder_material_path: str, spoon_path: str,
                                  spoon_material_path: str, parameters: dict) -> dict:
    """Read and validate authored USD values and resolved spoon bindings.

    This checks the live scene's USD configuration, not PhysX solver internals.
    Float attributes have float32 precision, hence the readback tolerance.
    """
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

    result = resolve_contact_pair_friction(parameters)
    result["audit_source"] = "live_scene_usd_materials_and_bindings"
    specs = [(powder_material_path, "particle_material")]
    if result["model"] != "legacy-max":
        specs.append((spoon_material_path, "spoon_material"))
    readback = {}
    for path, key in specs:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError(f"missing contact material: {path}")
        physics = UsdPhysics.MaterialAPI(prim)
        values = {"static_friction": float(physics.GetStaticFrictionAttr().Get()),
                  "dynamic_friction": float(physics.GetDynamicFrictionAttr().Get())}
        combine = str(PhysxSchema.PhysxMaterialAPI(prim).GetFrictionCombineModeAttr().Get())
        if combine != result["combine_mode"]:
            raise RuntimeError(f"unexpected friction combine mode at {path}: {combine}")
        for field, value in values.items():
            if not math.isclose(value, result[key][field], rel_tol=2e-6, abs_tol=1e-8):
                raise RuntimeError(f"contact material mismatch at {path}: {field}")
        readback[key] = {**values, "combine_mode": combine, "path": path}
    result["authored_materials"] = readback
    powder_root = powder_material_path.rsplit("/", 1)[0]
    particle_paths = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(powder_root)):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            if str(material.GetPath()) != powder_material_path:
                raise RuntimeError(f"powder material binding mismatch: {prim.GetPath()}")
            particle_paths.append(str(prim.GetPath()))
    if not particle_paths:
        raise RuntimeError(f"no powder colliders found: {powder_root}")
    result["particle_collider_binding_audit"] = {
        "all_matched": True, "count": len(particle_paths),
        "first_path": particle_paths[0], "last_path": particle_paths[-1],
        "paths_sha256": hashlib.sha256("\n".join(particle_paths).encode()).hexdigest(),
    }
    if result["model"] != "legacy-max":
        paths = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(spoon_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
                if str(material.GetPath()) != spoon_material_path:
                    raise RuntimeError(f"spoon material binding mismatch: {prim.GetPath()}")
                paths.append(str(prim.GetPath()))
        if not paths:
            raise RuntimeError(f"no spoon colliders found: {spoon_path}")
        result["spoon_collider_paths"] = paths
        p, s = readback["particle_material"], readback["spoon_material"]
        result["effective_from_authored_materials"] = {
            "particle_particle": {k: p[k] * p[k] for k in ("static_friction", "dynamic_friction")},
            "particle_spoon": {k: p[k] * s[k] for k in ("static_friction", "dynamic_friction")},
        }
    return result
