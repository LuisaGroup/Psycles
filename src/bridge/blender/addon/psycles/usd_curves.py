"""Restore whole-object USD assignments omitted by Blender's Curves reader."""

from __future__ import annotations

from typing import Any

import bpy


def _bound_material(prim: Any, imported: dict[Any, Any], usd_shade: Any) -> Any:
    binding = usd_shade.MaterialBindingAPI(prim)
    if binding.GetMaterialBindSubsets():
        return None
    # Blender's hook does not expose the chosen material purpose. Only a
    # single unambiguous binding is safe to apply to the whole data block.
    paths = set()
    for purpose in (usd_shade.Tokens.allPurpose, usd_shade.Tokens.preview, usd_shade.Tokens.full):
        material, _ = binding.ComputeBoundMaterial(purpose)
        if material:
            paths.add(material.GetPath())
    if len(paths) != 1:
        return None
    path = paths.pop()
    ids = imported.get(path) or imported.get(str(path), ())
    matches = [item for item in ids if isinstance(item, bpy.types.Material)]
    return matches[0] if len(matches) == 1 else None


def bind_curve_materials(context: Any) -> int:
    """Reuse only Blender IDs from this import, including renamed materials."""
    if not bpy.data.hair_curves or not hasattr(context, "get_prim_map"):
        return 0

    from pxr import UsdGeom, UsdShade

    stage = context.get_stage()
    imported = context.get_prim_map()
    pending = {}
    for path, ids in imported.items():
        for curves in ids:
            if not isinstance(curves, bpy.types.Curves) or curves.materials or curves.library:
                continue
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Curves):
                continue
            material = _bound_material(prim, imported, UsdShade)
            # Instanced prims can share data. Never let iteration order pick
            # a winner when those prims have different assignments.
            if curves in pending and pending[curves] != material:
                material = None
            pending[curves] = material

    assigned = 0
    for curves, material in pending.items():
        if material is not None:
            curves.materials.append(material)
            assigned += 1
    return assigned


if hasattr(bpy.types, "USDHook"):
    class PsyclesCurveMaterialHook(bpy.types.USDHook):
        bl_idname = "PSYCLES_USD_CURVE_MATERIALS"
        bl_label = "Psycles Curve Materials"
        bl_description = "Connect imported USD materials to unassigned hair curves"

        @staticmethod
        def on_import(context: Any) -> bool:
            bind_curve_materials(context)
            return True


def register() -> None:
    if hasattr(bpy.types, "USDHook"):
        bpy.utils.register_class(PsyclesCurveMaterialHook)


def unregister() -> None:
    if hasattr(bpy.types, "USDHook"):
        bpy.utils.unregister_class(PsyclesCurveMaterialHook)
