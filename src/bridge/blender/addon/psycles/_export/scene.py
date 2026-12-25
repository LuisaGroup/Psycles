"""Shared Blender scene records for in-memory synchronization and file export."""

from __future__ import annotations

from typing import Any

import bpy

from . import build_identity, manifest
from .attributes import GeometryRequests
from .geometry import (
    extract_native_curves_geometry,
    extract_particle_hair_geometry,
    object_has_particle_hair,
)
from .instances import cycles_object_is_geometry, extract_geometry_instance, extract_light
from .objects import ParticleSourceRegistry, uses_light_linking
from .shader_nodes import (
    CYCLES_BACKGROUND_SHADER_INDEX,
    cycles_shader_color_space,
    cycles_shader_indices,
    id_key,
    serialize_shader_tree,
)


class SceneExport:
    """Index one evaluated graph. The caller owns streams and any reusable mesh cache."""

    def __init__(self, scene: Any, view_layer: Any, depsgraph: Any, *, compile_scripts: bool) -> None:
        self.scene = scene
        self.view_layer = view_layer
        self.depsgraph = depsgraph
        self.is_viewport = getattr(depsgraph, "mode", "RENDER") == "VIEWPORT"
        self.compile_scripts = compile_scripts
        self.shader_color_space = cycles_shader_color_space()
        self.rec709_to_rgb = tuple(
            tuple(float(component) for component in row)
            for row in self.shader_color_space["rec709_to_rgb"]
        )
        self.requests = GeometryRequests()
        self.material_name = manifest.MaterialNames(bpy.data.materials)
        self.light_shader_indices, self.material_shader_indices = cycles_shader_indices(depsgraph)
        self.light_groups = {
            group.name: index for index, group in enumerate(view_layer.lightgroups)
        }
        self.object_count = 0
        self.primitive_offset = 0
        self.curve_offset = 0
        self.segment_offset = 0
        self.curve_shape = str(scene.cycles_curves.shape)
        self.curve_subdivisions = int(scene.cycles_curves.subdivisions)
        self.particle_sources = ParticleSourceRegistry(scene)
        self.uses_light_linking = False
        self.geometries: list[dict[str, Any]] = []
        self.curve_geometries: list[dict[str, Any]] = []
        self.lights: list[dict[str, Any]] = []
        self.mesh_indices: dict[tuple[Any, ...], int] = {}
        self.curve_indices: dict[tuple[Any, ...], int] = {}

    def _allocate_object(self, instance: Any) -> int:
        index = self.object_count
        self.object_count += 1
        self.uses_light_linking = self.uses_light_linking or uses_light_linking(instance)
        return index

    def object_indices(self, instance: Any, original: Any) -> tuple[int | None, int | None]:
        # The emitter and its particle hair are independent Cycles objects.
        surface = self._allocate_object(instance) if cycles_object_is_geometry(instance) else None
        hair = None
        if instance.show_particles and object_has_particle_hair(
            original, self.depsgraph, is_viewport=self.is_viewport
        ):
            hair = self._allocate_object(instance)
        return surface, hair

    def add_light(
        self, instance: Any, index: int | None, *, missing_shader_index: int | None = None
    ) -> None:
        if not instance.show_self or index is None:
            return
        light = instance.object.data
        shader = self.light_shader_indices.get(id_key(light), missing_shader_index)
        if shader is None:
            raise RuntimeError(
                "Cycles dependency graph did not expose the shader "
                f"identity for light data {light.name!r}"
            )
        self.lights.append(
            extract_light(
                instance, self.view_layer,
                particle_source=self.particle_sources.capture(instance),
                cycles_object_index=index, light_groups=self.light_groups,
                shader_index=shader, compile_scripts=self.compile_scripts,
            )
        )

    def add_mesh(self, key: tuple[Any, ...], data: dict[str, Any]) -> int:
        data["cycles_sync"] = {"primitive_offset": self.primitive_offset}
        self.primitive_offset += int(data["triangle_count"])
        index = len(self.geometries)
        self.mesh_indices[key] = index
        self.geometries.append(data)
        return index

    def add_curves(self, key: tuple[Any, ...], data: dict[str, Any]) -> int:
        data["cycles_sync"] = {
            "curve_offset": self.curve_offset, "segment_offset": self.segment_offset,
        }
        self.curve_offset += int(data["curve_count"])
        self.segment_offset += int(data["segment_count"])
        index = len(self.curve_geometries)
        self.curve_indices[key] = index
        self.curve_geometries.append(data)
        return index

    def placement(
        self, instance: Any, kind: str, geometry_index: int, object_index: int
    ) -> dict[str, Any]:
        return extract_geometry_instance(
            instance, kind, geometry_index, object_index, self.light_groups,
            self.particle_sources.capture(instance), self.view_layer,
        )

    def add_native_curves(
        self, instances: Any, instance: Any, object_index: int | None, stream: Any
    ) -> None:
        # Cycles assigns the hair geometry itself the object index. Particle
        # systems instead get a separate index in addition to their emitter.
        if object_index is None:
            return
        obj = instance.object
        slots = tuple(
            slot.material.as_pointer() if slot.material is not None else 0
            for slot in obj.material_slots
        )
        key = ("curves", obj.data.as_pointer(), slots, self.curve_shape, self.curve_subdivisions)
        index = self.curve_indices.get(key)
        if index is None:
            data = extract_native_curves_geometry(
                obj, stream, self.curve_shape, self.curve_subdivisions,
                self.material_name, self.requests.curve_attributes(obj),
            )
            if data is None:
                return
            index = self.add_curves(key, data)
        instances.append(self.placement(instance, "CURVE", index, object_index))

    def add_particle_hair(
        self, instances: Any, instance: Any, original: Any, object_index: int, stream: Any
    ) -> None:
        key = ("particle_hair", original.as_pointer(), self.curve_shape, self.curve_subdivisions)
        index = self.curve_indices.get(key)
        if index is None:
            data = extract_particle_hair_geometry(
                original, self.depsgraph, stream, self.curve_shape, self.curve_subdivisions,
                material_name=self.material_name, is_viewport=self.is_viewport,
                requested_color_attributes=self.requests.curve_attributes(original),
            )
            if data is None:
                return
            index = self.add_curves(key, data)
        instances.append(self.placement(instance, "CURVE", index, object_index))

    def _materials(self) -> list[dict[str, Any]]:
        # Unreferenced materials would affect shader identity and diagnostics
        # even though no exported geometry can reach them.
        used_material_names = {
            name
            for geometry in (*self.geometries, *self.curve_geometries)
            for name in geometry["material_slots"]
            if name is not None
        }
        materials = []
        for material in sorted(bpy.data.materials, key=lambda item: item.name):
            if self.material_name(material) not in used_material_names:
                continue
            cycles = getattr(material, "cycles", None)
            shader_index = self.material_shader_indices.get(id_key(material))
            mat_ps = getattr(material, "psycles", None)
            materials.append({
                "name": self.material_name(material),
                "use_transparent_shadow": bool(
                    getattr(material, "use_transparent_shadow", True)
                ),
                "use_bump_map_correction": bool(
                    getattr(cycles, "use_bump_map_correction", True)
                ),
                "dispersion_abbe": (
                    float(getattr(mat_ps, "dispersion_abbe", 0.0))
                    if mat_ps is not None
                    else 0.0
                ),
                "emission_sampling": str(getattr(cycles, "emission_sampling", "AUTO")),
                "volume_sampling": str(
                    getattr(cycles, "volume_sampling", "MULTIPLE_IMPORTANCE")
                ),
                "volume_interpolation": str(
                    getattr(cycles, "volume_interpolation", "LINEAR")
                ),
                "surface_render_method": getattr(material, "surface_render_method", None),
                "displacement_method": str(
                    getattr(
                        material,
                        "displacement_method",
                        getattr(cycles, "displacement_method", "BUMP"),
                    )
                ),
                "cycles_sync": (
                    {"shader_index": shader_index, "pass_id": int(material.pass_index)}
                    if shader_index is not None
                    else None
                ),
                "node_tree": (
                    serialize_shader_tree(material.node_tree, compile_scripts=self.compile_scripts)
                    if material.use_nodes and material.node_tree
                    else None
                ),
            })
        return materials

    def document(
        self,
        *,
        camera_data: dict[str, Any] | None,
        instances: list[dict[str, Any]] | dict[str, Any],
        binary_instances: bool = False,
        render_width: int | None = None,
        render_height: int | None = None,
    ) -> dict[str, Any]:
        scene = self.scene
        view_layer = self.view_layer
        # A box filter always has one pixel of support in Cycles.
        pixel_filter_type = str(scene.cycles.pixel_filter_type)
        filter_width = (
            1.0 if pixel_filter_type == "BOX" else float(scene.cycles.filter_width)
        )
        width = (
            int(render_width)
            if render_width is not None
            else int(scene.render.resolution_x)
        )
        height = (
            int(render_height)
            if render_height is not None
            else int(scene.render.resolution_y)
        )
        percentage = 100 if render_width is not None else int(scene.render.resolution_percentage)

        settings = getattr(scene, "psycles", None)
        return {
            "schema": "psycles.blender-scene.v3" if binary_instances else "psycles.blender-scene.v2",
            "cycles_sync": {
                "object_count": self.object_count + (1 if scene.world is not None else 0),
                "uses_light_linking": self.uses_light_linking,
            },
            "source": bpy.data.filepath,
            "blender": bpy.app.version_string,
            "blender_build": build_identity.current(bpy.app),
            "frame": scene.frame_current,
            "camera": camera_data,
            "render": {
                "width": width,
                "height": height,
                "percentage": percentage,
                "transparent": scene.render.film_transparent,
                "pixel_filter_type": pixel_filter_type,
                "filter_width": filter_width,
                "pass_alpha_threshold": float(view_layer.pass_alpha_threshold),
                "color_management": {
                    "display_device": scene.display_settings.display_device,
                    "view_transform": scene.view_settings.view_transform,
                    "look": scene.view_settings.look,
                    "exposure": float(scene.view_settings.exposure),
                    "gamma": float(scene.view_settings.gamma),
                    "use_curve_mapping": bool(scene.view_settings.use_curve_mapping),
                    "sequencer_color_space": scene.sequencer_colorspace_settings.name,
                    "shader_transforms": self.shader_color_space,
                },
                "cycles": manifest.cycles_settings(scene, is_viewport=self.is_viewport),
                "psycles": {
                    "spectrum_model": (
                        str(getattr(settings, "spectrum_model", "SRGB")).lower()
                    ),
                    "sampler_model": (
                        str(getattr(settings, "sampler_model", "TABULATED_SOBOL")).lower()
                    ),
                    "caustics_method": (
                        str(getattr(settings, "caustics_method", "NONE")).lower()
                    ),
                    "sms_unbiased": bool(
                        getattr(settings, "sms_unbiased", True)
                    ),
                    "sms_max_trials": int(
                        getattr(settings, "sms_max_trials", 16)
                    ),
                },
            },
            "geometries": self.geometries,
            "curve_geometries": self.curve_geometries,
            "instances": instances,
            "materials": self._materials(),
            "lights": self.lights,
            "world": (
                {
                    "name": scene.world.name,
                    "color": list(scene.world.color),
                    "sampling_method": str(
                        getattr(getattr(scene.world, "cycles", None), "sampling_method", "AUTOMATIC")
                    ),
                    "volume_sampling": str(
                        getattr(
                            getattr(scene.world, "cycles", None),
                            "volume_sampling",
                            "MULTIPLE_IMPORTANCE",
                        )
                    ),
                    "volume_interpolation": str(
                        getattr(
                            getattr(scene.world, "cycles", None),
                            "volume_interpolation",
                            "LINEAR",
                        )
                    ),
                    "sample_map_resolution": int(
                        getattr(
                            getattr(scene.world, "cycles", None),
                            "sample_map_resolution",
                            1024,
                        )
                    ),
                    "max_bounces": int(getattr(scene.world.cycles, "max_bounces", 1024)),
                    "use_shadows": bool(getattr(scene.world.cycles, "use_shadows", True)),
                    "visibility": {
                        "camera": bool(getattr(scene.world.cycles_visibility, "camera", True)),
                        "diffuse": bool(getattr(scene.world.cycles_visibility, "diffuse", True)),
                        "glossy": bool(getattr(scene.world.cycles_visibility, "glossy", True)),
                        "transmission": bool(
                            getattr(scene.world.cycles_visibility, "transmission", True)
                        ),
                        "shadow": bool(getattr(scene.world.cycles_visibility, "shadow", True)),
                        "volume_scatter": bool(
                            getattr(scene.world.cycles_visibility, "scatter", True)
                        ),
                    },
                    "cycles_sync": {
                        "shader_index": CYCLES_BACKGROUND_SHADER_INDEX,
                        "pass_id": 0,
                        "object_index": self.object_count,
                        "light_group": self.light_groups.get(
                            str(getattr(scene.world, "lightgroup", "")), -1
                        ),
                    },
                    "node_tree": (
                        serialize_shader_tree(scene.world.node_tree, world=True, compile_scripts=self.compile_scripts)
                        if scene.world.use_nodes
                        else None
                    ),
                }
                if scene.world
                else None
            ),
            # The renderer builds the environment map from the shader graph.
            "world_environment": None,
            "node_groups": [
                serialize_shader_tree(group, compile_scripts=self.compile_scripts)
                for group in sorted(bpy.data.node_groups, key=lambda item: item.name)
                if group.bl_idname == "ShaderNodeTree"
            ],
        }
