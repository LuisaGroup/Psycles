"""Regression for Blender 5.2 Camera Data raw-node export."""

from __future__ import annotations

import json
import pathlib
import runpy
import sys
import tempfile

import bpy


def _clear_scene() -> None:
    for datablocks in (
        bpy.data.objects,
        bpy.data.materials,
        bpy.data.meshes,
    ):
        for datablock in tuple(datablocks):
            datablocks.remove(datablock, do_unlink=True)


def _check_reuse(scene, camera, mesh) -> None:
    from psycles import scene_cache, scene_sync

    cache = scene_cache.MeshExtractionCache()

    def synchronize():
        return scene_sync.export_depsgraph_with_hash(
            bpy.context.evaluated_depsgraph_get(), scene=scene, mesh_cache=cache
        )

    def invalidate(_scene, graph):
        cache.invalidate_from_depsgraph(graph)

    handlers = bpy.app.handlers.depsgraph_update_post
    handlers.append(invalidate)
    try:
        before, geometry, _, key = synchronize()
        cold = cache.stats()
        camera.location.x += 2.0
        bpy.context.view_layer.update()
        moved, reused, _, moved_key = synchronize()
        warm = cache.stats()
        if cold[:3] != (0, 1, 1) or warm[:3] != (1, 1, 1):
            raise AssertionError(f"Camera-only edit did not reuse the mesh: {cold}, {warm}")
        if geometry != reused or key != moved_key:
            raise AssertionError("Moving the camera invalidated unchanged scene content")
        if json.loads(before)["camera"] == json.loads(moved)["camera"]:
            raise AssertionError("Reusing a mesh lost the camera update")

        mesh.vertices[0].co.x -= 1.0
        mesh.update()
        bpy.context.view_layer.update()
        _, edited, _, edited_key = synchronize()
        if edited == reused or edited_key == key or cache.stats()[:3] != (1, 2, 1):
            raise AssertionError(f"Stale geometry after editing a vertex: {cache.stats()}")
    finally:
        handlers.remove(invalidate)


def _main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(args) != 1:
        raise SystemExit("expected exporter path after '--'")
    exporter = pathlib.Path(args[0]).resolve()

    _clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    camera_data = bpy.data.cameras.new("Physical Camera")
    source_camera = bpy.data.objects.new("Physical Camera", camera_data)
    scene.collection.objects.link(source_camera)
    scene.camera = source_camera
    camera_data.lens = 25.5
    camera_data.sensor_width = 36.0
    camera_data.sensor_height = 24.0
    camera_data.sensor_fit = "AUTO"
    scene.render.pixel_aspect_x = 1.5
    scene.render.pixel_aspect_y = 1.0
    material = bpy.data.materials.new("Camera Data Export")
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    tree.nodes.clear()

    camera = tree.nodes.new("ShaderNodeCameraData")
    camera.name = "Camera Data Export"
    separate = tree.nodes.new("ShaderNodeSeparateXYZ")
    combine = tree.nodes.new("ShaderNodeCombineXYZ")
    emission = tree.nodes.new("ShaderNodeEmission")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(camera.outputs["View Vector"], separate.inputs["Vector"])
    tree.links.new(separate.outputs["X"], combine.inputs["X"])
    tree.links.new(camera.outputs["View Z Depth"], combine.inputs["Y"])
    tree.links.new(camera.outputs["View Distance"], combine.inputs["Z"])
    tree.links.new(combine.outputs["Vector"], emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])

    mesh = bpy.data.meshes.new("Camera Data Mesh")
    mesh.from_pydata(
        ((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0)),
        (),
        ((0, 1, 2),),
    )
    mesh.materials.append(material)
    surface = bpy.data.objects.new("Camera Data Surface", mesh)
    scene.collection.objects.link(surface)
    bpy.context.view_layer.update()

    with tempfile.TemporaryDirectory(
        prefix="psycles-camera-data-export-"
    ) as temporary:
        directory = pathlib.Path(temporary)
        old_argv = sys.argv
        try:
            sys.argv = [str(exporter), "--", str(directory)]
            runpy.run_path(str(exporter), run_name="__main__")
        finally:
            sys.argv = old_argv
        manifest = json.loads(
            (directory / "scene.json").read_text(encoding="utf-8")
        )

    from psycles import scene_sync

    memory, _, _ = scene_sync.export_depsgraph_memory(
        bpy.context.evaluated_depsgraph_get(), scene=scene
    )
    camera_payload = manifest["camera"]
    if json.loads(memory)["camera"] != camera_payload:
        raise AssertionError("Camera fields differ between Blender and the offline exporter")
    for key, expected in {
        "lens": 25.5,
        "sensor_width": 36.0,
        "sensor_height": 24.0,
        "sensor_fit": "AUTO",
        "pixel_aspect_x": 1.5,
        "pixel_aspect_y": 1.0,
    }.items():
        if camera_payload[key] != expected:
            raise AssertionError(f"Physical camera input lost: {key}: {camera_payload}")

    exported_material = next(
        item for item in manifest["materials"] if item["name"] == material.name
    )
    exported = next(
        node
        for node in exported_material["node_tree"]["nodes"]
        if node["name"] == camera.name
    )
    expected_outputs = (
        ("View Vector", "View Vector", "NodeSocketVector", True),
        ("View Z Depth", "View Z Depth", "NodeSocketFloat", True),
        ("View Distance", "View Distance", "NodeSocketFloat", True),
    )
    actual_outputs = tuple(
        (
            socket["identifier"],
            socket["name"],
            socket["type"],
            socket["linked"],
        )
        for socket in exported["outputs"]
    )
    if (
        exported["type"] != "CAMERA"
        or exported["bl_idname"] != "ShaderNodeCameraData"
        or exported["inputs"]
        or actual_outputs != expected_outputs
    ):
        raise AssertionError(f"Camera Data export contract changed: {exported}")
    _check_reuse(scene, source_camera, mesh)
    print("Psycles Camera Data export regression passed")


if __name__ == "__main__":
    _main()
