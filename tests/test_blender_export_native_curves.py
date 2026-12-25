"""Check Blender native hair on the file, F12 and viewport sync paths."""

from __future__ import annotations

import json
import pathlib
import runpy
import sys
import tempfile
from typing import Any

import bpy
import numpy as np

# A single-key strand between two valid strands must not displace their
# material indices, UVs or control points in the compact curve arrays.
_POINTS = np.array([
    (-0.7, -0.9, 0.0), (-0.7, 0.0, 0.0), (-0.7, 0.8, 0.0),
    (17.0, 1.0, 0.0),
    (0.7, -0.8, 0.0), (0.7, -0.2, 0.0), (0.7, 0.1, 0.0), (0.7, 0.9, 0.0),
], dtype=np.float32)
_RADII = np.array([0.17, 0.11, 0.04, 1.0, 0.09, 0.13, 0.08, 0.03], dtype=np.float32)
_STRAND = np.array([0.125, 0.25, 0.875], dtype=np.float32)
_DYE = np.linspace(0.0, 1.0, len(_POINTS), dtype=np.float32)
_KEEP = [0, 1, 2, 4, 5, 6, 7]


def _fixture() -> Any:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    camera.location = (0, 0, 5)
    scene.camera = camera
    scene.cycles_curves.shape = "RIBBONS"

    data = bpy.data.hair_curves.new("Strands")
    data.add_curves([3, 1, 4])
    data.attributes["position"].data.foreach_set("vector", _POINTS.ravel())
    data.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", _RADII)
    data.attributes.new("Mottle", "FLOAT", "CURVE").data.foreach_set("value", _STRAND)
    data.attributes.new("Dye", "FLOAT", "POINT").data.foreach_set("value", _DYE)
    data.attributes.new("Unrequested", "FLOAT", "CURVE")
    for name, field in (("Strand.Red", "Mottle"), ("Strand.Green", "Dye")):
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        tree = material.node_tree
        attr = tree.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = field
        bsdf = tree.nodes.get("Principled BSDF")
        tree.links.new(attr.outputs[2], bsdf.inputs["Roughness"])
        data.materials.append(material)
    indices = data.attributes.new("material_index", "INT", "CURVE")
    indices.data.foreach_set("value", np.array([1, 1, 0], dtype=np.int32))
    uv = data.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    uv.data.foreach_set("vector", np.array([0.25, 0.5, 0, 1, 0.75, 0.5], dtype=np.float32))

    obj = bpy.data.objects.new("Hair", data)
    scene.collection.objects.link(obj)
    obj.location = (0.25, -0.5, 0.1)
    obj.rotation_euler.z = 0.2
    obj.scale = (0.75, 1.1, 0.9)
    copy = bpy.data.objects.new("Hair.Copy", data)
    scene.collection.objects.link(copy)
    copy.location = (1.0, 0.0, -0.5)
    empty = bpy.data.objects.new("Empty Hair", bpy.data.hair_curves.new("Empty"))
    scene.collection.objects.link(empty)
    bpy.context.view_layer.update()
    return obj


def _check(doc: dict[str, Any], blob: bytes, radii: np.ndarray, names: set[str]) -> None:
    assert not doc["geometries"], "native hair must stay as curves"
    assert len(doc["curve_geometries"]) == 1, "linked placements must share one curve payload"
    hair = doc["curve_geometries"][0]
    assert hair["shape"] == {"THICK": "THICK", "RIBBONS": "RIBBON"}[bpy.context.scene.cycles_curves.shape]
    assert (hair["key_count"], hair["curve_count"], hair["segment_count"]) == (7, 2, 5)
    assert hair["cycles_sync"] == {"curve_offset": 0, "segment_offset": 0}
    assert hair["material_slots"] == ["Strand.Red", "Strand.Green"]
    assert {m["name"] for m in doc["materials"]} == set(hair["material_slots"])

    def values(section: dict[str, int], dtype: str) -> np.ndarray:
        return np.frombuffer(blob, dtype, section["bytes"] // 4, section["offset"])

    keys = values(hair["keys"], "<f4").reshape(-1, 4)
    np.testing.assert_array_equal(keys[:, :3], _POINTS[_KEEP])
    np.testing.assert_array_equal(keys[:, 3], radii[_KEEP])
    np.testing.assert_array_equal(values(hair["curve_first_key"], "<u4"), [0, 3])
    np.testing.assert_array_equal(values(hair["curve_material_slots"], "<u4"), [1, 0])
    np.testing.assert_allclose(values(hair["length"], "<f4"), [1.7, 1.7], atol=1.0e-6)
    np.testing.assert_allclose(values(hair["intercept"], "<f4")[[0, 2, 3, 6]], [0, 1, 0, 1])
    fields = {a["name"]: a for a in hair["generic_attributes"]}
    assert fields.keys() == {"Mottle", "Dye"}
    for field, domain, expected in (("Mottle", "CURVE", _STRAND[[0, 2]]), ("Dye", "POINT", _DYE[_KEEP])):
        assert fields[field]["type"] == "FLOAT" and fields[field]["domain"] == domain
        np.testing.assert_array_equal(values(fields[field]["values"], "<f4"), expected)
    assert hair["default_uv_layer"] == "surface_uv_coordinate"
    np.testing.assert_array_equal(
        values(hair["uv_layers"][0]["values"], "<f4"), [0.25, 0.5, 0.75, 0.5]
    )
    assert {i["name"] for i in doc["instances"]} == names
    assert len({i["cycles_sync"]["object_index"] for i in doc["instances"]}) == len(names)
    for instance in doc["instances"]:
        assert instance["geometry_type"] == "CURVE" and instance["geometry"] == 0
        matrix = bpy.data.objects[instance["name"]].matrix_world
        np.testing.assert_array_equal(instance["transform"], np.array(matrix).T.ravel())


def _main() -> None:
    tool = pathlib.Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    exporter = runpy.run_path(str(tool), run_name="psycles_native_curves_test")
    from psycles import scene_sync

    obj = _fixture()
    names = {"Hair", "Hair.Copy"}
    final = {}
    render_engine = exporter["_PsyclesExportRenderEngine"]
    render = render_engine.render

    def capture(self: Any, depsgraph: Any) -> None:
        assert depsgraph.mode == "RENDER"
        final["packet"] = scene_sync.export_depsgraph_with_hash(depsgraph)
        render(self, depsgraph)

    render_engine.render = capture
    with tempfile.TemporaryDirectory(prefix="psycles-native-curves-") as directory:
        previous = sys.argv
        try:
            sys.argv = [str(tool), "--", directory]
            exporter["_main"]()
        finally:
            sys.argv = previous
            render_engine.render = render
        output = pathlib.Path(directory)
        file_doc = json.loads((output / "scene.json").read_text(encoding="utf-8"))
        file_blob = (output / "geometry.bin").read_bytes()
        _check(file_doc, file_blob, _RADII, names)
        encoded, binary, _, _ = final["packet"]
        final_doc = json.loads(encoded)
        _check(final_doc, binary, _RADII, names)
        assert file_doc["curve_geometries"] == final_doc["curve_geometries"]
        assert file_blob == binary

    def viewport(radii: np.ndarray, visible: set[str]) -> bytes:
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        assert graph.mode == "VIEWPORT"
        encoded, binary, _, digest = scene_sync.export_depsgraph_with_hash(graph)
        _check(json.loads(encoded), binary, radii, visible)
        return digest

    before = viewport(_RADII, names)
    assert viewport(_RADII, names) == before
    bpy.context.scene.cycles_curves.shape = "THICK"
    thick = viewport(_RADII, names)
    assert thick != before, "shape must invalidate geometry"
    _STRAND[2] = 0.375
    obj.data.attributes["Mottle"].data.foreach_set("value", _STRAND)
    obj.data.update_tag()
    before = viewport(_RADII, names)
    assert thick != before, "scalar data must invalidate geometry"
    changed = _RADII.copy()
    changed[0] *= 2
    obj.data.attributes["radius"].data.foreach_set("value", changed)
    obj.data.update_tag()
    after = viewport(changed, names)
    assert after != before, "changing the strand radius must invalidate a cached scene"
    obj.location.x += 0.5
    assert viewport(changed, names) != after
    bpy.data.objects["Hair.Copy"].hide_viewport = True
    viewport(changed, {"Hair"})
    print("Native hair file, final-render and viewport sync passed")


if __name__ == "__main__":
    _main()
