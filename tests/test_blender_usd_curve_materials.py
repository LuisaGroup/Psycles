"""Exercise Blender's actual USD import and exact-ID native hair assignment."""

from __future__ import annotations

import pathlib
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import bpy


def _write_scene(path: pathlib.Path) -> Any:
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    def material(name: str, rgb: tuple[float, float, float]) -> Any:
        surface = UsdShade.Material.Define(stage, "/Looks/" + name)
        shader = UsdShade.Shader.Define(stage, "/Looks/" + name + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
        surface.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return surface

    red = material("Red", (1.0, 0.0, 0.0))
    green = material("Green", (0.0, 1.0, 0.0))
    parent = UsdGeom.Xform.Define(stage, "/Groom")
    UsdShade.MaterialBindingAPI.Apply(parent.GetPrim()).Bind(red)
    for i, name in enumerate(("/Groom/Inherited", "/Groom/Direct", "/Loose")):
        hair = UsdGeom.BasisCurves.Define(stage, name)
        hair.CreateTypeAttr("linear")
        hair.CreateCurveVertexCountsAttr([3])
        hair.CreatePointsAttr([(i, 0.0, 0.0), (i, 0.5, 0.1), (i, 1.0, 0.0)])
        hair.CreateWidthsAttr([0.08, 0.06, 0.02])
        hair.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        if i == 1:
            UsdShade.MaterialBindingAPI.Apply(hair.GetPrim()).Bind(green)
    stage.GetRootLayer().Save()
    return stage


def _check_bindings(hook: Any, stage: Any) -> None:
    from pxr import UsdShade

    # Blender can rename any of these IDs when an import collides with a
    # local material. A name lookup would pick an unrelated datablock.
    red = bpy.data.materials.new("Local.001")
    green = bpy.data.materials.new("Local.002")
    hair = bpy.data.hair_curves.new("Local strands")
    ids = {
        "/Looks/Red": [red],
        "/Looks/Green": [green],
        "/Groom/Inherited": [hair],
    }
    context = SimpleNamespace(get_stage=lambda: stage, get_prim_map=lambda: ids)
    assert hook.bind_curve_materials(context) == 1
    assert hair.materials[0] == red
    hair.materials[0] = green
    assert hook.bind_curve_materials(context) == 0 and hair.materials[0] == green
    hair.materials.clear()
    ids["/Groom/Direct"] = [hair]
    assert hook.bind_curve_materials(context) == 0 and not hair.materials
    del ids["/Groom/Direct"]
    del ids["/Looks/Red"]
    assert hook.bind_curve_materials(context) == 0 and not hair.materials
    ids["/Looks/Red"] = [red]
    direct = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/Groom/Direct"))
    direct.CreateMaterialBindSubset("Strands", [0], elementType="curve")
    del ids["/Groom/Inherited"]
    ids["/Groom/Direct"] = [hair]
    assert hook.bind_curve_materials(context) == 0 and not hair.materials
    del ids["/Groom/Direct"]
    ids["/Groom/Inherited"] = [hair]
    binding = UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/Groom/Inherited"))
    binding.Bind(UsdShade.Material.Get(stage, "/Looks/Green"), materialPurpose="preview")
    assert hook.bind_curve_materials(context) == 0 and not hair.materials


def _main() -> None:
    sys.path.insert(0, str(pathlib.Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
    from psycles import usd_curves

    bpy.ops.wm.read_factory_settings(use_empty=True)
    with tempfile.TemporaryDirectory(prefix="psycles-curve-usd-") as tmp:
        path = pathlib.Path(tmp) / "strands.usda"
        stage = _write_scene(path)
        usd_curves.register()
        try:
            for materials in (True, False):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                result = bpy.ops.wm.usd_import(
                    filepath=str(path), import_curves=True, import_materials=materials,
                    import_all_materials=materials, import_textures_mode="IMPORT_NONE",
                )
                assert "FINISHED" in result
                bindings = {
                    obj.name: [m.name for m in obj.data.materials]
                    for obj in bpy.context.scene.objects if obj.type == "CURVES"
                }
                assert bindings == {
                    "Inherited": ["Red"] if materials else [],
                    "Direct": ["Green"] if materials else [],
                    "Loose": [],
                }, bindings
            _check_bindings(usd_curves, stage)
        finally:
            usd_curves.unregister()
    print("Blender USD native hair bindings passed")


if __name__ == "__main__":
    _main()
