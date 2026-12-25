"""Export evaluated Blender scene data for the Psycles Luisa runtime.

Usage:

    blender scene.blend --background --python export_psycles_scene.py -- out [--binary-instances]

The output directory contains:

* scene.json: cameras, instances, lights, normalized node-tree data and
  byte ranges for geometry;
* geometry.bin: little-endian, tightly packed vertex/triangle streams;
* textures/: exact packed image payloads (or external source copies).

This exporter never evaluates, bakes, or replaces a shader graph. Blender and
Cycles remain the semantic source; node evaluation is lowered to Luisa DSL.
"""

from __future__ import annotations

import json
import pathlib
import struct
import sys
import traceback
from typing import Any

import bpy

_TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(_TOOLS.parent / "src/bridge/blender/addon"))
from blender_instance_stream import InstanceStream  # noqa: E402
from blender_image_export import export_images as _export_images  # noqa: E402
from psycles._export.geometry import geometry_cache_key, write_evaluated_mesh  # noqa: E402
from psycles._export.instances import extract_camera  # noqa: E402
from psycles._export.scene import SceneExport  # noqa: E402
import exporter_identity  # noqa: E402


_EXPORTER_IDENTITY = exporter_identity.current(pathlib.Path(__file__))


def _export_scene(
    output: pathlib.Path,
    depsgraph: Any,
    source_camera: Any | None,
    *,
    binary_instances: bool = False,
) -> None:
    scene = bpy.context.scene
    if depsgraph.mode != "RENDER":
        raise RuntimeError(
            "Psycles scene export requires Blender's RENDER dependency "
            f"graph, received {depsgraph.mode!r}"
        )

    records = SceneExport(scene, bpy.context.view_layer, depsgraph, compile_scripts=True)
    geometries = records.geometries
    curve_geometries = records.curve_geometries
    instances: list[dict[str, Any]] | InstanceStream = []
    required = records.requests.named(bpy.data.materials)
    with (output / "geometry.bin").open("wb") as stream:
        if binary_instances:
            instances = InstanceStream(stream)
        stream.write(b"PSYGEO3\0" if binary_instances else b"PSYGEO2\0")
        stream.write(struct.pack("<II", 3 if binary_instances else 2, 0))
        for object_instance in depsgraph.object_instances:
            obj = object_instance.object
            original = obj.original if obj.original is not None else obj
            source_object_index, hair_object_index = records.object_indices(object_instance, original)
            if original.hide_render:
                continue
            if obj.type == "LIGHT":
                records.add_light(object_instance, source_object_index)
                continue
            if obj.type == "CURVES":
                records.add_native_curves(instances, object_instance, source_object_index, stream)
                continue
            if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
                continue
            # Cycles syncs the emitter surface first, then its independent
            # hair object. OB_VISIBLE_SELF gates only the former.
            if (
                object_instance.show_self
                and source_object_index is not None
            ):
                key = geometry_cache_key(
                    obj, original, scene, object_instance.is_instance
                )
                geometry_index = records.mesh_indices.get(key)
                if geometry_index is None:
                    geometry_data = write_evaluated_mesh(
                        obj, original, depsgraph, stream, records.rec709_to_rgb,
                        material_name=records.material_name, requests=records.requests,
                        required=required,
                    )
                    if geometry_data is not None:
                        geometry_index = records.add_mesh(key, geometry_data)
                if geometry_index is not None:
                    instances.append(
                        records.placement(
                            object_instance, "MESH", geometry_index, source_object_index
                        )
                    )

            if hair_object_index is not None:
                records.add_particle_hair(
                    instances, object_instance, original, hair_object_index, stream
                )

        placements = instances.finish() if isinstance(instances, InstanceStream) else instances

    geometry_size = (output / "geometry.bin").stat().st_size
    for geometry in geometries:
        sections = [
            geometry[name]
            for name in (
                "positions",
                "normals",
                "uv",
                "generated",
                "indices",
                "triangle_material_slots",
            )
            if geometry.get(name) is not None
        ]
        for optional_name in ("uv_tangents", "triangle_random_per_island"):
            if geometry.get(optional_name) is not None:
                sections.append(geometry[optional_name])
        island_edges = geometry.get("island_edges")
        if island_edges is not None:
            sections.append(island_edges["edges"])
        sections.extend(
            attribute["values"]
            for attribute in geometry["color_attributes"]
        )
        sections.extend(
            attribute["byte_values"]
            for attribute in geometry["color_attributes"]
            if attribute.get("byte_values") is not None
        )
        sections.extend(
            attribute["values"]
            for attribute in geometry.get("generic_attributes", ())
        )
        for uv_layer in geometry["uv_layers"]:
            sections.append(uv_layer["values"])
            if uv_layer.get("tangents") is not None:
                sections.append(uv_layer["tangents"])
        pointiness_source = geometry.get("pointiness_source")
        if pointiness_source is not None:
            sections.append(pointiness_source["point_normals"])
            sections.append(pointiness_source["edges"])
        for section in sections:
            end = int(section["offset"]) + int(section["bytes"])
            if (
                int(section["offset"]) < 0
                or int(section["bytes"]) < 0
                or end > geometry_size
            ):
                raise RuntimeError(
                    f"incomplete geometry.bin section for "
                    f"{geometry['name']!r}: {section}, "
                    f"file size {geometry_size}"
                )
    for geometry in curve_geometries:
        for name in (
            "keys",
            "curve_first_key",
            "curve_material_slots",
            "intercept",
            "length",
            "random",
        ):
            section = geometry[name]
            end = int(section["offset"]) + int(section["bytes"])
            if (
                int(section["offset"]) < 0
                or int(section["bytes"]) < 0
                or end > geometry_size
            ):
                raise RuntimeError(
                    f"incomplete geometry.bin section for "
                    f"{geometry['name']!r}: {section}, "
                    f"file size {geometry_size}"
                )
        for uv_layer in geometry["uv_layers"]:
            section = uv_layer["values"]
            end = int(section["offset"]) + int(section["bytes"])
            if (
                int(section["offset"]) < 0
                or int(section["bytes"]) < 0
                or end > geometry_size
            ):
                raise RuntimeError(
                    f"incomplete geometry.bin UV section for "
                    f"{geometry['name']!r}: {section}, "
                    f"file size {geometry_size}"
                )
        for attribute in geometry["color_attributes"]:
            section = attribute["values"]
            end = int(section["offset"]) + int(section["bytes"])
            if (
                int(section["offset"]) < 0
                or int(section["bytes"]) < 0
                or end > geometry_size
            ):
                raise RuntimeError(
                    "incomplete geometry.bin curve-color section for "
                    f"{geometry['name']!r}: {section}, "
                    f"file size {geometry_size}"
                )

    payload = records.document(
        camera_data=extract_camera(scene, depsgraph, source_camera),
        instances=placements,
        binary_instances=binary_instances,
    )
    payload["exporter"] = _EXPORTER_IDENTITY
    payload["images"] = _export_images(output)
    (output / "scene.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Exported {len(geometries)} meshes, "
        f"{len(curve_geometries)} curve geometries, "
        f"{len(instances)} "
        f"instances, {len(payload['materials'])} materials, "
        f"{len(payload['images'])} images to {output}"
    )


_EXPORT_OUTPUT: pathlib.Path | None = None
_EXPORT_CAMERA: Any | None = None
_EXPORT_BINARY_INSTANCES = False
_EXPORT_COMPLETED = False
_EXPORT_ERROR: BaseException | None = None


class _PsyclesExportRenderEngine(bpy.types.RenderEngine):
    """Obtain the same final-render dependency graph consumed by Cycles."""

    bl_idname = "PSYCLES_SCENE_EXPORT"
    bl_label = "Psycles Scene Export"
    bl_use_preview = False

    def render(self, depsgraph: Any) -> None:
        global _EXPORT_COMPLETED, _EXPORT_ERROR
        try:
            if _EXPORT_OUTPUT is None:
                raise RuntimeError("Psycles export output was not initialized")
            _export_scene(
                _EXPORT_OUTPUT,
                depsgraph,
                _EXPORT_CAMERA,
                binary_instances=_EXPORT_BINARY_INSTANCES,
            )
            _EXPORT_COMPLETED = True
        except BaseException as error:
            _EXPORT_ERROR = error
            traceback.print_exc()
            raise


def _main() -> None:
    global _EXPORT_OUTPUT, _EXPORT_CAMERA
    global _EXPORT_BINARY_INSTANCES
    global _EXPORT_COMPLETED, _EXPORT_ERROR

    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not args or args[1:] not in ([], ["--binary-instances"]):
        raise SystemExit("expected output directory and optional --binary-instances after '--'")
    _EXPORT_BINARY_INSTANCES = len(args) == 2
    output = pathlib.Path(args[0]).resolve()
    output.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    original_engine = scene.render.engine
    original_camera = scene.camera
    temporary_camera = None
    _EXPORT_OUTPUT = output
    _EXPORT_CAMERA = original_camera
    _EXPORT_COMPLETED = False
    _EXPORT_ERROR = None

    # Blender's final-render operator requires a camera before it constructs
    # the RENDER dependency graph. Preserve camera-less scene semantics in the
    # payload by keeping the original camera separately and removing this
    # temporary object immediately after export.
    if original_camera is None:
        camera_data = bpy.data.cameras.new(
            "__Psycles Export Temporary Camera"
        )
        temporary_camera = bpy.data.objects.new(
            "__Psycles Export Temporary Camera",
            camera_data,
        )
        scene.collection.objects.link(temporary_camera)
        scene.camera = temporary_camera

    bpy.utils.register_class(_PsyclesExportRenderEngine)
    try:
        scene.render.engine = _PsyclesExportRenderEngine.bl_idname
        bpy.ops.render.render()
    finally:
        scene.render.engine = original_engine
        scene.camera = original_camera
        if temporary_camera is not None:
            camera_data = temporary_camera.data
            bpy.data.objects.remove(temporary_camera, do_unlink=True)
            bpy.data.cameras.remove(camera_data)
        bpy.utils.unregister_class(_PsyclesExportRenderEngine)

    if _EXPORT_ERROR is not None:
        raise _EXPORT_ERROR
    if not _EXPORT_COMPLETED:
        raise RuntimeError(
            "Blender did not invoke the Psycles final-render export engine"
        )


if __name__ == "__main__":
    _main()
