"""Map evaluated Blender objects to light, placement and camera records."""

from __future__ import annotations

from typing import Any

import bpy

from . import hashing, objects
from .shader_nodes import original_id, serialize_shader_tree


def column_major(matrix: Any) -> list[float]:
    return [float(matrix[row][column]) for column in range(4) for row in range(4)]


def instance_ray_visibility(object_instance: Any) -> dict[str, bool]:
    """Intersect child and instancer ray visibility as in BlenderSync."""
    obj = object_instance.object
    parent = object_instance.parent if object_instance.is_instance else None

    def visible(property_name: str) -> bool:
        result = bool(getattr(obj, property_name))
        if parent is not None and parent != obj:
            result = result and bool(getattr(parent, property_name))
        return result

    return {
        "camera": visible("visible_camera"),
        "diffuse": visible("visible_diffuse"),
        "glossy": visible("visible_glossy"),
        "transmission": visible("visible_transmission"),
        "shadow": visible("visible_shadow"),
        "volume_scatter": visible("visible_volume_scatter"),
    }


def cycles_object_is_geometry(object_instance: Any) -> bool:
    if not object_instance.show_self:
        return False
    obj = object_instance.object
    if obj.data is None:
        return False
    is_cycles_geometry = isinstance(obj.data, bpy.types.Mesh) or obj.type in {
        "VOLUME",
        "CURVES",
        "POINTCLOUD",
        "LIGHT",
    }
    return is_cycles_geometry and any(instance_ray_visibility(object_instance).values())


def _random_id(object_instance: Any) -> int:
    if object_instance.is_instance:
        return int(object_instance.random_id) & hashing.UINT32_MASK
    return objects.object_random_id(object_instance.object.name) & hashing.UINT32_MASK


def extract_light(
    object_instance: Any,
    view_layer: Any,
    *,
    particle_source: dict[str, Any] | None,
    cycles_object_index: int,
    light_groups: dict[str, int],
    shader_index: int,
    compile_scripts: bool = False,
) -> dict[str, Any]:
    obj = object_instance.object
    light = obj.data
    cycles = getattr(light, "cycles", None)
    use_temperature = bool(getattr(light, "use_temperature", False))
    temperature_color = (
        list(light.temperature_color) if use_temperature else [1.0, 1.0, 1.0]
    )
    size = (
        float(light.shadow_soft_size)
        if light.type in {"POINT", "SPOT"}
        else float(getattr(light, "size", 0.0))
    )
    return {
        "name": obj.name,
        "shader_name": original_id(light).name,
        "type": light.type,
        "transform": column_major(object_instance.matrix_world),
        "color": list(light.color),
        "temperature_color": temperature_color,
        "energy": float(light.energy),
        "exposure": float(getattr(light, "exposure", 0.0)),
        "normalize": bool(getattr(light, "normalize", True)),
        "shape": getattr(light, "shape", "POINT"),
        "size": size,
        "size_y": float(getattr(light, "size_y", 0.0)),
        "spread": float(getattr(light, "spread", 3.141592653589793)),
        "spot_size": float(getattr(light, "spot_size", 0.7853981633974483)),
        "spot_blend": float(getattr(light, "spot_blend", 0.15)),
        "angle": float(getattr(light, "angle", 0.0)),
        "use_soft_falloff": bool(getattr(light, "use_soft_falloff", False)),
        "use_multiple_importance_sampling": bool(
            getattr(cycles, "use_multiple_importance_sampling", True)
        ),
        "is_portal": bool(getattr(cycles, "is_portal", False)),
        "is_caustics_light": bool(getattr(cycles, "is_caustics_light", False)),
        "max_bounces": int(getattr(cycles, "max_bounces", 1024)),
        "cast_shadow": bool(getattr(light, "use_shadow", True)),
        "visibility": instance_ray_visibility(object_instance),
        "is_shadow_catcher": objects.shadow_catcher(object_instance),
        **objects.object_properties(object_instance, view_layer),
        "random_id": _random_id(object_instance),
        "particle_index": 0 if particle_source is None else particle_source["source_index"],
        "cycles_particle_source": particle_source,
        "cycles_sync": {
            "object_index": cycles_object_index,
            "light_group": objects.light_group(object_instance, light_groups),
            "shader_index": shader_index,
            # BlenderSync assigns pass IDs only to material shaders.
            "pass_id": 0,
        },
        "node_tree": (
            serialize_shader_tree(light.node_tree, light=True, compile_scripts=compile_scripts)
            if light.use_nodes
            else None
        ),
    }


def extract_geometry_instance(
    object_instance: Any,
    geometry_type: str,
    geometry_index: int,
    cycles_object_index: int,
    light_groups: dict[str, int],
    particle_source: dict[str, Any] | None,
    view_layer: Any,
) -> dict[str, Any]:
    return {
        "name": object_instance.object.name,
        "geometry_type": geometry_type,
        "geometry": geometry_index,
        "transform": column_major(object_instance.matrix_world),
        "persistent_id": list(object_instance.persistent_id),
        "is_instance": bool(object_instance.is_instance),
        "particle_index": 0 if particle_source is None else particle_source["source_index"],
        "cycles_particle_source": particle_source,
        "random_id": _random_id(object_instance),
        **objects.object_properties(object_instance, view_layer),
        "ambient_occlusion_distance": objects.object_ao_distance(object_instance),
        "visibility": instance_ray_visibility(object_instance),
        "is_shadow_catcher": objects.shadow_catcher(object_instance),
        "cycles_sync": {
            "object_index": cycles_object_index,
            "light_group": objects.light_group(object_instance, light_groups),
        },
    }


def camera_focus_distance(camera: Any, depsgraph: Any) -> float:
    """Project the target or pose bone onto camera Z when a focus object is set."""
    dof = camera.data.dof
    focus_object = dof.focus_object
    if focus_object is None:
        return max(float(dof.focus_distance), 1.0e-5)

    focus_object = focus_object.evaluated_get(depsgraph)
    focus_transform = focus_object.matrix_world
    focus_subtarget = str(getattr(dof, "focus_subtarget", ""))
    pose = getattr(focus_object, "pose", None)
    if pose is not None and focus_subtarget:
        pose_bone = pose.bones.get(focus_subtarget)
        if pose_bone is not None:
            focus_transform = focus_transform @ pose_bone.matrix

    camera_transform = camera.matrix_world
    view_direction = camera_transform.col[2].xyz.normalized()
    camera_to_focus = camera_transform.translation - focus_transform.translation
    return max(abs(float(view_direction.dot(camera_to_focus))), 1.0e-5)


def normalized_transform(matrix: Any) -> Any:
    """Normalize each camera axis independently and preserve translation."""
    transform = matrix.copy()
    for column_index in range(3):
        column = transform.col[column_index].xyz.normalized()
        for row_index in range(3):
            transform[row_index][column_index] = column[row_index]
    return transform


def extract_camera(
    scene: Any,
    depsgraph: Any,
    source_camera: Any | None,
) -> dict[str, Any] | None:
    if source_camera is None:
        return None
    camera = source_camera.evaluated_get(depsgraph)
    return {
        "name": camera.name,
        "type": camera.data.type,
        "transform": column_major(normalized_transform(camera.matrix_world)),
        "angle": float(camera.data.angle),
        "angle_x": float(camera.data.angle_x),
        "angle_y": float(camera.data.angle_y),
        "sensor_fit": str(camera.data.sensor_fit),
        "lens": float(camera.data.lens),
        "sensor_width": float(camera.data.sensor_width),
        "sensor_height": float(camera.data.sensor_height),
        "pixel_aspect_x": float(scene.render.pixel_aspect_x),
        "pixel_aspect_y": float(scene.render.pixel_aspect_y),
        "ortho_scale": float(camera.data.ortho_scale),
        "shift_x": float(camera.data.shift_x),
        "shift_y": float(camera.data.shift_y),
        "clip_start": float(camera.data.clip_start),
        "clip_end": float(camera.data.clip_end),
        "dof": {
            "enabled": bool(camera.data.dof.use_dof),
            "focus_distance": camera_focus_distance(camera, depsgraph),
            "fstop": float(camera.data.dof.aperture_fstop),
            "blades": int(camera.data.dof.aperture_blades),
            "rotation": float(camera.data.dof.aperture_rotation),
            "ratio": float(camera.data.dof.aperture_ratio),
        },
    }
