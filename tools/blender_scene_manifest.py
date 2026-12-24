"""Emit a deterministic, machine-readable manifest for a Blender scene.

Run with:

    blender scene.blend --background --python blender_scene_manifest.py -- out.json

The manifest is intentionally descriptive rather than a Psycles scene export.
It is used to drive feature coverage before any lowering policy is applied.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Any

import bpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src/bridge/blender/addon"))
from psycles._export.manifest import (  # noqa: E402
    MaterialNames, cycles_settings, image_export_name, node_tree,
)


def _material_manifest(material: Any, names: MaterialNames) -> dict[str, Any]:
    return {
        "name": names(material),
        "use_nodes": material.use_nodes,
        "surface_render_method": getattr(
            material, "surface_render_method", None
        ),
        "use_transparency_overlap": getattr(
            material, "use_transparency_overlap", None
        ),
        "node_tree": node_tree(material.node_tree, compile_scripts=True),
    }


def _object_manifest(obj: Any, names: MaterialNames) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": obj.name,
        "type": obj.type,
        "hide_render": obj.hide_render,
        "matrix_world": [
            value for row in obj.matrix_world for value in row
        ],
        "materials": [
            names(slot.material)
            for slot in obj.material_slots
        ],
        "modifiers": [
            {
                "name": modifier.name,
                "type": modifier.type,
                "show_render": modifier.show_render,
            }
            for modifier in obj.modifiers
        ],
    }
    if obj.type == "MESH":
        result["mesh"] = {
            "name": obj.data.name,
            "vertices": len(obj.data.vertices),
            "edges": len(obj.data.edges),
            "polygons": len(obj.data.polygons),
            "uv_layers": [layer.name for layer in obj.data.uv_layers],
            "color_attributes": [
                {
                    "name": attribute.name,
                    "domain": attribute.domain,
                    "data_type": attribute.data_type,
                }
                for attribute in obj.data.color_attributes
            ],
            "has_custom_normals": obj.data.has_custom_normals,
        }
    elif obj.type == "LIGHT":
        light = obj.data
        result["light"] = {
            "name": light.name,
            "type": light.type,
            "color": list(light.color),
            "energy": light.energy,
            "use_shadow": light.use_shadow,
            "shape": getattr(light, "shape", None),
            "size": getattr(light, "size", None),
            "size_y": getattr(light, "size_y", None),
            "spread": getattr(light, "spread", None),
            "angle": getattr(light, "angle", None),
            "spot_size": getattr(light, "spot_size", None),
            "spot_blend": getattr(light, "spot_blend", None),
            "use_nodes": light.use_nodes,
            "node_tree": node_tree(light.node_tree, compile_scripts=True),
        }
    elif obj.type == "CAMERA":
        camera = obj.data
        result["camera"] = {
            "name": camera.name,
            "type": camera.type,
            "lens": camera.lens,
            "sensor_fit": camera.sensor_fit,
            "sensor_width": camera.sensor_width,
            "sensor_height": camera.sensor_height,
            "clip_start": camera.clip_start,
            "clip_end": camera.clip_end,
            "dof": {
                "use_dof": camera.dof.use_dof,
                "focus_object": (
                    camera.dof.focus_object.name
                    if camera.dof.focus_object
                    else None
                ),
                "focus_distance": camera.dof.focus_distance,
                "aperture_fstop": camera.dof.aperture_fstop,
                "aperture_blades": camera.dof.aperture_blades,
                "aperture_rotation": camera.dof.aperture_rotation,
                "aperture_ratio": camera.dof.aperture_ratio,
            },
        }
    return result


def _image_manifest(image: Any) -> dict[str, Any]:
    packed_size = 0
    if image.packed_file is not None:
        packed_size = image.packed_file.size
    return {
        "name": image_export_name(image),
        "source": image.source,
        "filepath": image.filepath,
        "filepath_raw": image.filepath_raw,
        "colorspace": image.colorspace_settings.name,
        "alpha_mode": image.alpha_mode,
        "size": list(image.size),
        "packed": image.packed_file is not None,
        "packed_size": packed_size,
        "tiles": [
            {
                "number": tile.number,
                "label": tile.label,
            }
            for tile in image.tiles
        ],
    }


def _main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) != 1:
        raise SystemExit(
            "expected output path after '--': blender scene.blend "
            "--background --python blender_scene_manifest.py -- out.json"
        )
    output = pathlib.Path(argv[0]).resolve()
    scene = bpy.context.scene
    names = MaterialNames(bpy.data.materials)
    node_counts: collections.Counter[str] = collections.Counter()
    for material in bpy.data.materials:
        if material.use_nodes and material.node_tree:
            node_counts.update(
                node.bl_idname for node in material.node_tree.nodes
            )
    if scene.world and scene.world.use_nodes and scene.world.node_tree:
        node_counts.update(
            node.bl_idname for node in scene.world.node_tree.nodes
        )
    for light in bpy.data.lights:
        if light.use_nodes and light.node_tree:
            node_counts.update(
                node.bl_idname for node in light.node_tree.nodes
            )
    for group in bpy.data.node_groups:
        node_counts.update(node.bl_idname for node in group.nodes)

    manifest = {
        "schema": "psycles.blender-manifest.v1",
        "source": bpy.data.filepath,
        "blender": {
            "version": bpy.app.version_string,
            "version_cycle": bpy.app.version_cycle,
            "build_hash": bpy.app.build_hash.decode("ascii"),
        },
        "scene": {
            "name": scene.name,
            "engine": scene.render.engine,
            "camera": scene.camera.name if scene.camera else None,
            "frame": scene.frame_current,
            "render": {
                "resolution_x": scene.render.resolution_x,
                "resolution_y": scene.render.resolution_y,
                "resolution_percentage": scene.render.resolution_percentage,
                "film_transparent": scene.render.film_transparent,
            },
            "cycles": cycles_settings(scene),
            "view_settings": {
                "look": scene.view_settings.look,
                "view_transform": scene.view_settings.view_transform,
                "exposure": scene.view_settings.exposure,
                "gamma": scene.view_settings.gamma,
            },
        },
        "summary": {
            "objects": len(bpy.data.objects),
            "materials": len(bpy.data.materials),
            "meshes": len(bpy.data.meshes),
            "lights": len(bpy.data.lights),
            "cameras": len(bpy.data.cameras),
            "images": len(bpy.data.images),
            "node_types": dict(sorted(node_counts.items())),
        },
        "objects": [
            _object_manifest(obj, names)
            for obj in sorted(bpy.data.objects, key=lambda item: item.name)
        ],
        "materials": [
            _material_manifest(material, names)
            for material in sorted(
                bpy.data.materials, key=lambda item: item.name
            )
        ],
        "world": (
            {
                "name": scene.world.name,
                "use_nodes": scene.world.use_nodes,
                "color": list(scene.world.color),
                "node_tree": node_tree(scene.world.node_tree, compile_scripts=True),
            }
            if scene.world
            else None
        ),
        "images": [
            _image_manifest(image)
            for image in sorted(bpy.data.images, key=lambda item: item.name)
        ],
        "node_groups": [
            node_tree(group, compile_scripts=True)
            for group in sorted(
                bpy.data.node_groups, key=lambda item: item.name
            )
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(
        "PSYCLES_MANIFEST "
        f"objects={manifest['summary']['objects']} "
        f"materials={manifest['summary']['materials']} "
        f"node_types={len(node_counts)} "
        f"output={output}"
    )


if __name__ == "__main__":
    _main()
